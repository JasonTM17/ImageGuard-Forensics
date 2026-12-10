"""LiveDemoStudioDialog — phòng trình diễn Camera USB & đối chứng Deepfake khép kín."""

from __future__ import annotations

import contextlib
import json
import logging
import secrets
import threading
import time
from collections.abc import Callable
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
    Qt,
    QThreadPool,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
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
from imageguard.evaluation.face_swap_demo import (
    PreparedSourceFace,
    list_demo_source_faces,
    prepare_source_face,
    render_before_after_comparison_plate,
    synthesize_face_swap_file,
    synthesize_face_swap_prepared,
)
from imageguard.evaluation.live_tamper_demo import synthesize_live_copymove_file
from imageguard.evaluation.virtual_camera import (
    LatestVirtualCameraPublisher,
    VirtualCameraError,
)
from imageguard.forensics.localize.heatmap import overlay_mask, render_heatmap
from imageguard.forensics.ml.multi_camera_forensics import (
    IDENTITY_STATUS_VI,
    format_suspect_camera_vi,
)
from imageguard.ingest.camera import (
    _open_capture,
    _read_frame_from_device,
    capture_dual_device_frames,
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
    friendly_camera_names,
    load_preferred_camera,
    resolve_camera_index,
    save_preferred_camera,
)
from imageguard.ui.widgets.image_canvas import ndarray_to_qpixmap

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

_METHOD_SHORT = (
    ("deepfake_physics", "Physics CFA/SRM & FFT"),
    ("deepfake_cues", "DeepfakeCues (6 trụ cột)"),
    ("deepfake_ml", "GenConViT-ED (ML)"),
    ("deepfake_screen_coc", "CoC Xception (Màn hình)"),
    ("deepfake_effort", "Effort CLIP ViT-L/14"),
    ("deepfake_ensemble", "Ensemble hợp nhất"),
)
_PLATE_BAR_SHORT = (
    ("deepfake_physics", "Physics CFA/SRM"),
    ("deepfake_cues", "6 trụ cột DIP"),
    ("deepfake_ml", "GenConViT-ED"),
    ("deepfake_screen_coc", "CoC Xception"),
    ("deepfake_effort", "Effort CLIP L/14"),
    ("deepfake_ensemble", "Ensemble hợp nhất"),
)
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


class _StudioSignals(QObject):
    progress = Signal(int, str)
    completed = Signal(str, object, str)


class _StudioWorker(QRunnable):
    """Chạy tác vụ camera/Face-Swap/phân tích trên nền để không đơ giao diện."""

    def __init__(
        self,
        op: str,
        task: Callable[[Callable[[int, str], None], threading.Event], object],
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self._op = op
        self._task = task
        self.cancelled = threading.Event()
        self.signals = _StudioSignals()

    def _emit_progress(self, pct: int, msg: str) -> None:
        if not self.cancelled.is_set():
            self.signals.progress.emit(int(pct), str(msg))

    def run(self) -> None:
        value, error = None, ""
        try:
            if not self.cancelled.is_set():
                value = self._task(self._emit_progress, self.cancelled)
        except Exception as exc:  # noqa: BLE001 - khoanh lỗi thiết bị/mô hình gọn cho UI
            error = sanitize_exception_text(exc)
        finally:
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


def _score_lines(report: ForensicReport, mode: str = "faceswap") -> list[str]:
    by_m = _method_map(report)
    vtxt = strings.VERDICT_LABEL.get(
        report.overall_verdict.value, report.overall_verdict.value
    )
    lines = [f"Tổng thể: {vtxt}"]
    items = (
        _COPYMOVE_SHORT
        if mode == "copymove"
        else (_SCREEN_SHORT if mode == "screen" else _METHOD_SHORT)
    )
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
    finished = Signal(object)
    failed = Signal(str)


class _VcamCheckWorker(QRunnable):
    """Chấm một khung đang phát lên virtual camera bằng engine thật."""

    def __init__(
        self, frame: np.ndarray, cfg: Any, analyzer: Any = None
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self._frame = frame.copy()
        self._cfg = cfg
        self._analyzer = analyzer
        self.signals = _VcamCheckSignals()

    def run(self) -> None:
        try:
            if self._analyzer is None:
                from imageguard.forensics.video import FrameAnalyzer

                self._analyzer = FrameAnalyzer(
                    ["deepfake_effort", "deepfake_physics"], self._cfg
                )
            result = self._analyzer.analyze(
                self._frame, source_name="virtual-camera-self-check"
            )
        except Exception as exc:  # noqa: BLE001 - báo lỗi gọn cho UI
            self.signals.failed.emit(sanitize_exception_text(exc))
            return
        self.signals.finished.emit((result, self._analyzer))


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
    """Khung gửi lên OBS Virtual Camera khi chưa có kết quả ghép mặt cho khung hiện tại."""
    frame = np.full((height, width, 3), 18, dtype=np.uint8)
    if min(width, height) < 64:
        return frame
    cv2.putText(
        frame,
        "Dang cho khung ghep mat...",
        (max(16, width // 14), max(36, height // 2)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (220, 230, 240),
        2,
        cv2.LINE_AA,
    )
    return frame


class LiveDemoStudioDialog(QDialog):
    """Phòng trình diễn khép kín: Camera trực tiếp -> Gắn Deepfake -> Đối chứng."""

    _live_cam_opened = Signal(int, object)
    _live_cam_failed = Signal(int, str)
    _live_det_ready = Signal(int)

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
        self._closed = False
        self._shutting_down = False
        self._live_running = threading.Event()
        self._live_opening = False
        self._live_open_gen = 0

        self._live_timer = QTimer(self)
        # Poll the latest frame at display cadence so a 30 FPS camera need not
        # wait another whole camera period when it just misses a timer tick.
        self._live_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._live_timer.setInterval(16)
        self._live_timer.timeout.connect(self._on_live_tick)
        self._live_cap = None
        self._cam_reader_thread: threading.Thread | None = None
        self._cam_frame_lock = threading.Lock()
        self._cam_frame_cond = threading.Condition(self._cam_frame_lock)
        self._cam_latest_frame: np.ndarray | None = None
        self._vcam: LatestVirtualCameraPublisher | None = None
        self._retiring_vcam: LatestVirtualCameraPublisher | None = None
        self._vcam_status_text = ""
        self._vcam_wait_cache: dict[tuple[int, int], np.ndarray] = {}
        self._last_vcam_frame: np.ndarray | None = None
        self._live_telemetry_vals: tuple[float, float, float, str] = (0.0, 0.0, 0.0, "")
        self._vcam_check_worker: Any = None
        self._vcam_check_analyzer: Any = None
        self._live_tick_count = 0
        self._live_last_ts = 0.0
        self._live_fps = 0.0
        self._live_face: tuple[tuple[int, int, int, int], np.ndarray] | None = None
        self._last_raw_frame: np.ndarray | None = None
        self._donor_cache: dict[tuple[str, int], PreparedSourceFace] = {}
        self._neural_cache_lock = threading.Lock()
        self._neural_swappers: dict[str, Any] = {}
        self._neural_donor_cache: dict[tuple[str, str, int], dict[str, Any]] = {}
        self._live_neural_lock = threading.Lock()
        self._live_neural_busy = False
        self._live_neural_pending: Callable[[], None] | None = None
        self._live_neural_last_input: np.ndarray | None = None
        self._live_neural_thread: threading.Thread | None = None
        self._live_neural_result: np.ndarray | None = None
        self._live_neural_mask: np.ndarray | None = None
        self._live_neural_prev_pts: np.ndarray | None = None
        self._live_neural_meta: dict[str, Any] = {}
        self._live_euro_filter: Any = None
        self._live_neural_error = ""
        self._live_rt_swappers: dict[str, Any] = {}
        self._live_comp: Any = None
        # W5 (12/2026): luồng dò mặt riêng để luồng UI không gánh YuNet mỗi tick.
        self._det_thread: Any = None
        self._det_lock = threading.Lock()
        self._det_latest: Any = None
        self._live_mesh_requested = False
        self._live_mesh_latest: tuple[int, np.ndarray, np.ndarray] | None = None
        self._cam_frame_seq = 0
        self._live_processed_seq = 0
        self._live_rendered_det_seq = -1
        self._live_swap_fresh = False
        self._live_swap_ready = False
        self._live_swap_gen = 0
        self._live_cam_opened.connect(self._on_live_cam_opened)
        self._live_cam_failed.connect(self._on_live_cam_failed)
        self._live_det_ready.connect(
            self._on_live_det_ready, Qt.ConnectionType.QueuedConnection
        )

        self._compare_result: dict[str, Any] | None = None
        self._compare_mode: str = "faceswap"
        self._dual_result_path: Path | None = None
        self._cross_result: dict[str, Any] | None = None
        self._burst_paths: dict[str, Path] | None = None
        self._results_dir: Path | None = None
        self._curtain_frames: dict[str, np.ndarray] | None = None
        self._temp_paths: set[Path] = set()
        self._temp_lock = threading.Lock()
        self._swap_error_msg: str = ""

        self.selected_path: Path | None = None
        self.recommended_methods: list[str] = []
        self.send_to_enhance: bool = False

        self.setWindowTitle(strings.LIVE_DEMO_TITLE)
        # W5 (12/2026): dialog Qt mặc định thiếu nút phóng to/thu nhỏ — thêm vào
        # để xếp cửa sổ khi cần màn hình rộng; vẫn resize tự do + size grip.
        self.setWindowFlags(
            self.windowFlags()
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowMinimizeButtonHint
        )
        self.setMinimumSize(960, 600)
        self.setSizeGripEnabled(True)
        self.resize(1400, 860)
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)

        # Hàng 1: chọn camera + live + dual camera
        cam_row = QHBoxLayout()
        cam_row.addWidget(QLabel("Thiết bị Camera:"))
        self.cmb_camera = QComboBox()
        self._populate_initial_cameras()
        self.cmb_camera.currentIndexChanged.connect(self._on_camera_changed)
        cam_row.addWidget(self.cmb_camera, 1)

        self.btn_refresh_cams = QPushButton("Dò thiết bị")
        self.btn_refresh_cams.clicked.connect(self.refresh_cameras)
        cam_row.addWidget(self.btn_refresh_cams)

        self.btn_live = QPushButton(strings.LIVE_DEMO_START)
        self.btn_live.setToolTip("Phím tắt: F8")
        self.btn_live.clicked.connect(self._toggle_live)
        cam_row.addWidget(self.btn_live)

        self.btn_dual_demo = QPushButton(strings.LIVE_DEMO_DUAL_BTN)
        self.btn_dual_demo.clicked.connect(self.run_dual_camera_capture)
        cam_row.addWidget(self.btn_dual_demo)

        self.btn_cross_cam_demo = QPushButton(strings.LIVE_DEMO_CROSS_CAM_BTN)
        self.btn_cross_cam_demo.setToolTip(
            "Phím tắt: F10 — chụp đồng bộ 2 camera, tráo mặt Camera phụ rồi "
            "đối chiếu danh tính ArcFace + Physics CFA/SRM."
        )
        self.btn_cross_cam_demo.clicked.connect(self.run_cross_camera_tamper_demo)
        cam_row.addWidget(self.btn_cross_cam_demo)
        root.addLayout(cam_row)

        # Hàng 2: cấu hình Face-Swap trực tiếp + preview mặt nguồn + HUD
        swap_row = QHBoxLayout()
        self.chk_live_swap = QCheckBox(strings.LIVE_DEMO_SWAP_CHK)
        swap_row.addWidget(self.chk_live_swap)
        self.chk_live_fast = QCheckBox("Nhanh")
        self.chk_live_fast.setChecked(True)
        self.chk_live_fast.setToolTip(
            "Mặt cập nhật ~1–2 fps (HyperSwap-256 + mask XSeg + pha Laplacian, "
            "mask cache bất đồng bộ) thay vì ~0,2 fps của pipeline đầy đủ; "
            "tắt để dùng pipeline đầy đủ. Ảnh chụp F5/F9 luôn dùng pipeline đầy đủ."
        )
        swap_row.addWidget(self.chk_live_fast)

        self.chk_live_restore = QCheckBox("Phục hồi mặt (GFPGAN)")
        # W5 (12/2026): đo thật trên CUDA EP, GFPGAN vẫn ~0,4 s/lần (op rơi về
        # CPU) nên tự bật theo GPU sẽ kéo nhịp mặt tụt ~10 fps → 4 fps; mặc định
        # tắt ở luồng live, bật tay khi cần nét tối đa.
        self.chk_live_restore.setChecked(False)
        self.chk_live_restore.setToolTip(
            "GFPGAN 1.4 làm nét chi tiết da/mắt sau khi ghép. Đo 12/2026: mỗi lần "
            "~0,4 s kể cả trên GPU nên mặc định tắt ở luồng live để giữ nhịp mượt; "
            "bật tay khi cần nét tối đa (ảnh chụp F5/F9 luôn phục hồi nếu có model)."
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

        swap_row.addWidget(QLabel("Khuôn mặt nguồn:"))
        self.cmb_donor = QComboBox()
        for label, path in list_demo_source_faces():
            self.cmb_donor.addItem(label, str(path))
        self.cmb_donor.setPlaceholderText("Chưa chọn — bấm Chọn ảnh nguồn…")
        self.cmb_donor.currentIndexChanged.connect(self._on_donor_or_engine_changed)
        swap_row.addWidget(self.cmb_donor, 1)

        self.btn_browse_donor = QPushButton("Chọn ảnh nguồn…")
        self.btn_browse_donor.clicked.connect(self._browse_donor_file)
        swap_row.addWidget(self.btn_browse_donor)

        swap_row.addWidget(QLabel("Hòa trộn:"))
        self.cmb_blend = QComboBox()
        self.cmb_blend.addItem("Poisson + Làm mịn da", ("poisson", True))
        self.cmb_blend.addItem("Poisson chuẩn", ("poisson", False))
        self.cmb_blend.addItem("Pha biên mềm (Feather)", ("feather", False))
        swap_row.addWidget(self.cmb_blend)

        self.chk_hud = QCheckBox(strings.LIVE_DEMO_HUD_CHK)
        self.chk_hud.setChecked(True)
        swap_row.addWidget(self.chk_hud)
        root.addLayout(swap_row)
        self._refresh_donor_thumb()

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
        vcam_row.addWidget(self.chk_virtual_cam)
        self.lbl_virtual_cam = QLabel("Virtual camera: chưa bật")
        self.lbl_virtual_cam.setWordWrap(True)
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
        vcam_row.addWidget(self.btn_meet_cam)
        root.addLayout(vcam_row)

        vcam_check_row = QHBoxLayout()
        self.btn_vcam_check = QPushButton("Kiểm tra Deepfake bằng model")
        self.btn_vcam_check.setToolTip(
            "Chấm khung đang phát lên virtual camera bằng deepfake_effort + "
            "deepfake_physics (tự kiểm tra khép kín)."
        )
        apply_a11y(
            self.btn_vcam_check,
            "Chạy model kiểm tra khung đang phát lên virtual camera",
        )
        self.btn_vcam_check.clicked.connect(self._run_vcam_self_check)
        self.btn_vcam_check.setEnabled(False)
        vcam_check_row.addWidget(self.btn_vcam_check)
        self.lbl_vcam_check = QLabel("")
        self.lbl_vcam_check.setWordWrap(True)
        vcam_check_row.addWidget(self.lbl_vcam_check, 1)
        root.addLayout(vcam_check_row)

        # Thân chính chia đôi: Trái = Viewfinder + Telemetry | Phải = Đối chứng Khép kín
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left = QWidget()
        ll = QVBoxLayout(left)
        self.lbl_live = QLabel(
            "Nhấn 'Bật Camera trực tiếp' hoặc 'Chụp & Đối chứng Khép kín'"
        )
        self.lbl_live.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_live.setMinimumSize(480, 360)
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
        ll.addWidget(self.lbl_telemetry)

        self.lbl_warning = QLabel("")
        self.lbl_warning.setWordWrap(True)
        self.lbl_warning.setStyleSheet(
            "background:#fef3c7; color:#92400e; border:1px solid #f59e0b; "
            "padding:5px; border-radius:4px;"
        )
        self.lbl_warning.hide()
        ll.addWidget(self.lbl_warning)

        self.lbl_err = QLabel("")
        self.lbl_err.setWordWrap(True)
        self.lbl_err.setStyleSheet("color:#b91c1c;")
        self.lbl_err.hide()
        ll.addWidget(self.lbl_err)
        splitter.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)

        self.btn_compare = QPushButton(strings.LIVE_DEMO_COMPARE_BTN)
        self.btn_compare.setToolTip("Phím tắt: F5")
        self.btn_compare.setStyleSheet(
            "font-weight:bold; padding:8px; background:#1d4ed8; color:white; "
            "border-radius:4px;"
        )
        self.btn_compare.clicked.connect(lambda: self.run_closed_loop_comparison())
        rl.addWidget(self.btn_compare)

        self.btn_screen_recap = QPushButton(strings.LIVE_DEMO_SCREEN_BTN)
        self.btn_screen_recap.setToolTip("Phím tắt: F6")
        self.btn_screen_recap.clicked.connect(lambda: self.run_screen_recapture_check())
        self.btn_live_copymove = QPushButton(strings.LIVE_DEMO_COPYMOVE_BTN)
        self.btn_live_copymove.setToolTip("Phím tắt: F7")
        self.btn_live_copymove.clicked.connect(
            lambda: self.run_live_copymove_comparison()
        )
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
        burst_row.addWidget(self.btn_burst_control, 1)
        burst_row.addWidget(QLabel(strings.LIVE_DEMO_BURST_FRAMES_LBL))
        self.spin_burst_frames = QSpinBox()
        self.spin_burst_frames.setRange(3, 12)
        self.spin_burst_frames.setValue(5)
        apply_a11y(self.spin_burst_frames, strings.LIVE_DEMO_BURST_FRAMES_LBL)
        burst_row.addWidget(self.spin_burst_frames)
        burst_engine_row = QHBoxLayout()
        burst_engine_row.addWidget(QLabel("Engine:"))
        self.cmb_burst_engine = QComboBox()
        from imageguard.evaluation.neural_swap import (
            facedancer_available,
            neural_swap_error,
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
        self.cmb_burst_engine.addItem("Classical (Laplacian + Giữ kính)", "poisson")

        if neural_swap_error() is None:
            self.cmb_burst_engine.setCurrentIndex(0)
        else:
            p_idx = self.cmb_burst_engine.findData("poisson")
            self.cmb_burst_engine.setCurrentIndex(max(0, p_idx))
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

        self.lbl_compare_status = QLabel(
            "Phím tắt: F8 Camera · F5 Face-Swap · F6 Quay màn hình USB · "
            "F7 Copy-Move · F9 Burst đa cam · F10 Tráo mặt 2 cam"
        )
        self.lbl_compare_status.setWordWrap(True)
        self.lbl_compare_status.setStyleSheet("color:#4b5563;")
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
            "Hiện lớp phủ trực quan vùng nghi vấn trên ảnh ghép"
        )
        self.chk_show_mask.setChecked(True)
        self.chk_show_mask.toggled.connect(self._refresh_compare_views)
        rl.addWidget(self.chk_show_mask)
        vis_row = QHBoxLayout()
        self.cmb_overlay_mode = QComboBox()
        self.cmb_overlay_mode.addItem("Lớp phủ đỏ (Mask)", "mask")
        self.cmb_overlay_mode.addItem("Bản đồ nhiệt CFA/SRM", "heatmap")
        self.cmb_overlay_mode.addItem("Sai khác vùng mặt (Zone Diff)", "diff")
        self.cmb_overlay_mode.currentIndexChanged.connect(self._refresh_compare_views)
        vis_row.addWidget(self.cmb_overlay_mode)
        rl.addLayout(vis_row)

        curtain_row = QHBoxLayout()
        self.cmb_curtain = QComboBox()
        self.cmb_curtain.addItem("Gốc | Deepfake", "orig_fake")
        self.cmb_curtain.addItem("Gốc | CFA/SRM", "orig_heat")
        self.cmb_curtain.addItem("Deepfake | CFA/SRM", "fake_heat")
        self.cmb_curtain.currentIndexChanged.connect(self._update_curtain)
        curtain_row.addWidget(self.cmb_curtain)
        self.slider_curtain = QSlider(Qt.Orientation.Horizontal)
        self.slider_curtain.setRange(0, 1000)
        self.slider_curtain.setValue(500)
        self.slider_curtain.setSingleStep(10)
        apply_a11y(self.slider_curtain, "Kéo rèm so sánh trước và sau")
        self.slider_curtain.valueChanged.connect(self._update_curtain)
        curtain_row.addWidget(self.slider_curtain, 1)
        rl.addLayout(curtain_row)
        self.lbl_curtain = QLabel("Kéo rèm: trái là ảnh trước, phải là ảnh sau")
        self.lbl_curtain.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_curtain.setMinimumHeight(140)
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

        self.btn_open_enhance = QPushButton("Hiệu chuẩn Camera (Tăng cường)")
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

        action_row.addWidget(self.btn_open_orig)
        action_row.addWidget(self.btn_open_fake)
        action_row.addWidget(self.btn_open_enhance)
        action_row.addStretch(1)
        action_row2 = QHBoxLayout()
        action_row2.addWidget(self.btn_save_plate)
        action_row2.addWidget(self.btn_open_results)
        action_row2.addStretch(1)
        action_row2.addWidget(self.btn_close)
        rl.addLayout(action_row)
        rl.addLayout(action_row2)

        # W5 (12/2026): cột phải nhiều hàng nút → cuộn được khi cửa sổ thấp;
        # preview trái ăn nhiều chỗ hơn khi phóng to.
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right_scroll.setWidget(right)
        splitter.addWidget(right_scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([660, 740])
        root.addWidget(splitter, 1)
        apply_a11y(self, strings.LIVE_DEMO_TITLE)
        self.chk_live_swap.toggled.connect(self._on_live_swap_toggled)
        self.chk_live_fast.toggled.connect(self._reset_live_swap)
        self.cmb_blend.currentIndexChanged.connect(self._reset_live_swap)
        self._init_shortcuts()

    def _init_shortcuts(self) -> None:
        self._sc_compare = QShortcut(QKeySequence("F5"), self)
        self._sc_compare.activated.connect(
            lambda: (
                self.run_closed_loop_comparison()
                if self.btn_compare.isEnabled()
                else None
            )
        )
        self._sc_screen = QShortcut(QKeySequence("F6"), self)
        self._sc_screen.activated.connect(
            lambda: (
                self.run_screen_recapture_check()
                if self.btn_screen_recap.isEnabled()
                else None
            )
        )
        self._sc_copymove = QShortcut(QKeySequence("F7"), self)
        self._sc_copymove.activated.connect(
            lambda: (
                self.run_live_copymove_comparison()
                if self.btn_live_copymove.isEnabled()
                else None
            )
        )
        self._sc_live = QShortcut(QKeySequence("F8"), self)
        self._sc_live.activated.connect(
            lambda: self._toggle_live() if self.btn_live.isEnabled() else None
        )
        self._sc_burst = QShortcut(QKeySequence("F9"), self)
        self._sc_burst.activated.connect(
            lambda: (
                self.run_burst_multi_camera_control()
                if self.btn_burst_control.isEnabled()
                else None
            )
        )
        self._sc_cross = QShortcut(QKeySequence("F10"), self)
        self._sc_cross.activated.connect(
            lambda: (
                self.run_cross_camera_tamper_demo()
                if self.btn_cross_cam_demo.isEnabled()
                else None
            )
        )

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
        head.setStyleSheet("border:none;")
        lay.addWidget(head)

        thumb = QLabel("Chưa có ảnh")
        thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb.setMinimumSize(210, 160)
        thumb.setStyleSheet(
            "background:#f8fafc; color:#64748b; border:1px solid #e2e8f0;"
        )
        lay.addWidget(thumb)

        verdict = QLabel("—")
        verdict.setAlignment(Qt.AlignmentFlag.AlignCenter)
        verdict.setWordWrap(True)
        verdict.setStyleSheet("border:none; font-weight:bold; padding:4px;")
        lay.addWidget(verdict)

        scores = QLabel("")
        scores.setWordWrap(True)
        scores.setStyleSheet("border:none; color:#1f2937; font-size:12px;")
        lay.addWidget(scores, 1)
        return frame, head, thumb, verdict, scores

    def _populate_initial_cameras(self) -> None:
        self.cmb_camera.clear()
        names = friendly_camera_names()
        indices = list(range(max(2, len(names))))[:4]
        for idx in indices:
            self.cmb_camera.addItem(format_camera_label(idx, names), idx)
        # Khôi phục lựa chọn đã lưu; fallback tử tế nếu thiết bị vắng mặt.
        preferred = load_preferred_camera(0)
        chosen, fell_back = resolve_camera_index(preferred, indices)
        pos = self.cmb_camera.findData(chosen)
        if pos >= 0:
            self.cmb_camera.setCurrentIndex(pos)
        if fell_back:
            self._show_error(
                f"Camera đã lưu (index={preferred}) không còn khả dụng; "
                f"tạm dùng index={chosen}. Cắm lại thiết bị hoặc chọn nguồn khác."
            )

    def _current_camera_index(self) -> int:
        data = self.cmb_camera.currentData()
        return int(data) if isinstance(data, int) else 0

    def _on_camera_changed(self, *_args) -> None:
        save_preferred_camera(self._current_camera_index())
        self.stop_live_preview()

    def _on_donor_or_engine_changed(self, *_args) -> None:
        self._refresh_donor_thumb()
        self._reset_live_swap()

    def _on_live_swap_toggled(self, checked: bool) -> None:
        self._reset_live_swap()
        if not checked and self.chk_virtual_cam.isChecked():
            self._close_virtual_camera()
            self.btn_meet_cam.setEnabled(True)

    def _reset_live_swap(self) -> None:
        with self._live_neural_lock:
            self._live_swap_gen += 1
            self._live_neural_pending = None
            self._live_neural_last_input = None
            self._live_neural_result = None
            self._live_neural_mask = None
            self._live_neural_prev_pts = None
            self._live_neural_meta = {}
            self._live_euro_filter = None
            self._live_neural_error = ""
            self._live_swap_fresh = False
            self._live_swap_ready = False
        if self._live_comp is not None:
            self._live_comp.reset()
        if self._vcam is not None:
            self._vcam.clear_pending()
        self._last_vcam_frame = None
        if hasattr(self, "btn_vcam_check"):
            self.btn_vcam_check.setEnabled(False)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        """Ô ảnh nguồn: bấm để phóng to; rèm so sánh: kéo trực tiếp trên ảnh."""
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

    def _browse_donor_file(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn ảnh khuôn mặt nguồn (Face-Swap)",
            "",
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
        if val == "neural_hyperswap":
            return "reconstruction"
        if val == "neural_facedancer":
            return "expression"
        return "identity"

    def _selected_engine(self) -> str:
        val = str(self.cmb_burst_engine.currentData() or "poisson")
        if val in ("neural", "neural_hyperswap", "neural_facedancer"):
            from imageguard.evaluation.neural_swap import neural_swap_error

            model_check = "facedancer" if val == "neural_facedancer" else None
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
                swapper, default_boost = build_swapper(eff_goal)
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

    def _on_virtual_cam_toggled(self, checked: bool) -> None:
        if checked:
            self._set_vcam_status(
                "Virtual camera: bật Camera trực tiếp để phát lên OBS"
            )
        else:
            self._close_virtual_camera()
            if hasattr(self, "btn_meet_cam") and not self._closed:
                self.btn_meet_cam.setEnabled(True)

    def _send_virtual_camera(self, frame_bgr: np.ndarray) -> None:
        """Đưa khung cho worker OBS; các khung sau có thể thay khung còn chờ."""
        if self._closed or not self.chk_virtual_cam.isChecked():
            return
        if not self.chk_live_swap.isChecked():
            self._set_vcam_status(
                "Virtual camera: cần bật 'Gắn Deepfake trực tiếp' trước."
            )
            return
        if self._retiring_vcam is not None:
            if not self._retiring_vcam.close(timeout=0.0):
                self._set_vcam_status("Virtual camera: đang đợi phiên trước dừng")
                return
            self._retiring_vcam = None
        h, w = frame_bgr.shape[:2]
        out_frame = frame_bgr
        is_waiting = False
        if not self._live_swap_ready:
            # Chờ khi chưa có khung ghép mặt hợp lệ, kể cả khi đang phát mà mất dấu.
            cached_w = self._vcam_wait_cache.get((w, h))
            if cached_w is None:
                cached_w = _vcam_waiting_frame(w, h)
                self._vcam_wait_cache[(w, h)] = cached_w
            out_frame = cached_w
            is_waiting = True
            self._last_vcam_frame = None
            self.btn_vcam_check.setEnabled(False)
        try:
            if self._vcam is None:
                self._vcam = LatestVirtualCameraPublisher(fps=30)
            self._vcam.submit(out_frame, waiting=is_waiting)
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
        if published.waiting or not self._live_swap_ready:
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
        self.btn_vcam_check.setEnabled(self._vcam_check_worker is None)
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
        self._last_vcam_frame = None
        if hasattr(self, "btn_vcam_check"):
            self.btn_vcam_check.setEnabled(False)
        if vcam is not None and not vcam.close():
            self._retiring_vcam = vcam
        status = "đang giải phóng thiết bị" if self._retiring_vcam is not None else "đã dừng"
        self._set_vcam_status(f"Virtual camera: {status}")

    def _start_meet_camera(self) -> None:
        """Một nút: gắn Deepfake + phát Virtual Camera + mở camera chính."""
        if self._closed:
            return
        donor = self.cmb_donor.currentData()
        if not isinstance(donor, str) or not Path(donor).is_file():
            self._show_error(
                "Chọn ảnh khuôn mặt nguồn trước khi bật Deepfake Camera cho Meet."
            )
            return
        if not self.chk_live_swap.isChecked():
            self.chk_live_swap.setChecked(True)
        if not self.chk_virtual_cam.isChecked():
            self.chk_virtual_cam.setChecked(True)
        if not self.chk_virtual_cam.isChecked():
            return
        if self._current_camera_index() > 0 and len(friendly_camera_names()) <= 1:
            self._show_error(
                "Lưu ý: index camera > 0 có thể là OBS Virtual Camera — hãy chọn "
                "[0] Integrated Webcam để tránh tự quay vòng."
            )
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
        self.btn_vcam_check.setEnabled(False)
        self.lbl_vcam_check.setText("Đang chấm khung bằng model…")
        worker = _VcamCheckWorker(frame, self._svc.cfg, self._vcam_check_analyzer)
        worker.signals.finished.connect(self._on_vcam_check_done)
        worker.signals.failed.connect(self._on_vcam_check_failed)
        self._vcam_check_worker = worker
        self._vcam_pool.start(worker)

    def _on_vcam_check_done(self, payload: object) -> None:
        self._vcam_check_worker = None
        if isinstance(payload, tuple) and len(payload) == 2:
            result, analyzer = payload
            self._vcam_check_analyzer = analyzer
        else:
            result = payload
        self.btn_vcam_check.setEnabled(self._last_vcam_frame is not None)
        verdict = getattr(result, "verdict", None)
        key = verdict.value if verdict is not None else "inconclusive"
        label = strings.VERDICT_LABEL.get(key, key)
        scores = []
        for outcome in getattr(result, "outcomes", []):
            if outcome.score is not None:
                scores.append(f"{outcome.spec}={outcome.score:.2f}".replace(".", ","))
        self.lbl_vcam_check.setText(
            f"Tự kiểm tra: {label}" + (" · " + " · ".join(scores) if scores else "")
        )
        color = strings.VERDICT_COLOR.get(key)
        if color:
            self.lbl_vcam_check.setStyleSheet(
                f"color: {color}; font-weight: 600;"
            )

    def _on_vcam_check_failed(self, message: str) -> None:
        self._vcam_check_worker = None
        self.btn_vcam_check.setEnabled(self._last_vcam_frame is not None)
        self.lbl_vcam_check.setText(f"Tự kiểm tra lỗi: {message}")

    def _toggle_live(self) -> None:
        if self._live_timer.isActive() or self._live_opening:
            self.stop_live_preview()
        else:
            self.start_live_preview()

    def start_live_preview(self) -> None:
        if (
            self._worker is not None
            or self._closed
            or self._live_timer.isActive()
            or self._live_opening
        ):
            return
        self.lbl_err.hide()
        idx = self._current_camera_index()
        self._live_opening = True
        self._live_open_gen += 1
        gen = self._live_open_gen
        self._live_running.set()
        with self._cam_frame_lock:
            self._cam_latest_frame = None
            self._cam_frame_seq = 0
        self._live_processed_seq = 0
        self._live_rendered_det_seq = -1
        with self._det_lock:
            self._det_latest = None
            self._live_mesh_latest = None
        self._live_swap_ready = False
        self._last_vcam_frame = None
        self.btn_live.setText(strings.LIVE_DEMO_STOP)
        self.lbl_telemetry.setText(f"Đang mở camera [{idx}]…")

        def _cam_worker() -> None:
            cap = None
            try:
                cap = _open_capture(idx)
                if not cap.isOpened():
                    with contextlib.suppress(Exception):
                        cap.release()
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
                    with contextlib.suppress(Exception):
                        cap.release()
                    return
                self._live_cap = cap
                self._live_cam_opened.emit(gen, cap)
                consec_fail = 0
                while (
                    self._live_running.is_set()
                    and not self._closed
                    and gen == self._live_open_gen
                ):
                    ok, frame = cap.read()
                    if (
                        ok
                        and frame is not None
                        and isinstance(frame, np.ndarray)
                        and frame.size > 0
                    ):
                        consec_fail = 0
                        with self._cam_frame_lock:
                            if gen != self._live_open_gen:
                                break
                            self._cam_latest_frame = frame
                            self._cam_frame_seq += 1
                            self._cam_frame_cond.notify_all()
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
                if cap is not None:
                    with contextlib.suppress(Exception):
                        cap.release()
                self._live_cam_failed.emit(
                    gen,
                    f"Lỗi camera index={idx}: {sanitize_exception_text(exc)}",
                )

        t = threading.Thread(target=_cam_worker, name="LiveCameraReader", daemon=True)
        self._cam_reader_thread = t
        t.start()
        det_t = threading.Thread(
            target=self._det_worker, args=(gen,), name="LiveFaceDetector", daemon=True
        )
        self._det_thread = det_t
        det_t.start()

    @Slot(int, object)
    def _on_live_cam_opened(self, gen: int, cap: object) -> None:
        if (
            self._closed
            or not self._live_running.is_set()
            or gen != self._live_open_gen
        ):
            self._live_opening = False
            with contextlib.suppress(Exception):
                cap.release()  # type: ignore[attr-defined]
            return
        self._live_opening = False
        self._live_cap = cap
        self._live_tick_count = 0
        self._live_last_ts = 0.0
        self._live_fps = 0.0
        self._live_face = None
        self._live_timer.start()

    @Slot(int, str)
    def _on_live_cam_failed(self, gen: int, message: str) -> None:
        if gen != self._live_open_gen or self._closed:
            return
        self._live_opening = False
        self.stop_live_preview()
        self._show_error(message)

    def stop_live_preview(self) -> None:
        self._live_running.clear()
        self._live_mesh_requested = False
        self._live_opening = False
        self._live_open_gen += 1
        with self._cam_frame_lock:
            self._cam_frame_cond.notify_all()
        if self._live_timer.isActive():
            self._live_timer.stop()
        reader = self._cam_reader_thread
        self._cam_reader_thread = None
        if (
            reader is not None
            and reader.is_alive()
            and reader is not threading.current_thread()
        ):
            reader.join(timeout=1.5)
        if self._live_cap is not None:
            try:
                self._live_cap.release()
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).debug("live_cap release ignored: %s", exc)
            self._live_cap = None
        with self._cam_frame_lock:
            self._cam_latest_frame = None
        self._live_rendered_det_seq = -1
        with self._det_lock:
            self._det_latest = None
            self._live_mesh_latest = None
        self._live_face = None
        self._reset_live_swap()
        self._close_virtual_camera()
        if hasattr(self, "btn_meet_cam"):
            self.btn_meet_cam.setEnabled(True)
        if hasattr(self, "btn_live"):
            self.btn_live.setText(strings.LIVE_DEMO_START)

    def _schedule_live_neural_swap(
        self, frame_bgr: np.ndarray, source_path: Path, engine_mode: str = "neural"
    ) -> None:
        from imageguard.evaluation.neural_swap import OneEuroLandmarkFilter

        with self._live_neural_lock:
            if self._closed or not self._live_running.is_set():
                return
            gen_now = self._live_swap_gen
            if self._live_euro_filter is None:
                self._live_euro_filter = OneEuroLandmarkFilter(fps=12.0)
            euro = self._live_euro_filter

        swap_goal = self._selected_swap_goal()
        use_rt = self._live_realtime_fast()
        restore = self._live_restore_enabled()
        donor_label = self.cmb_donor.currentText()
        blend_mode, smooth_skin = self.cmb_blend.currentData()

        def _run() -> None:
            snap = frame_bgr
            err_msg = ""
            swapped_out: np.ndarray | None = None
            new_pts: np.ndarray | None = None
            new_mask: np.ndarray | None = None
            meta_out: dict[str, Any] = {}
            try:
                with self._live_neural_lock:
                    if self._closed or gen_now != self._live_swap_gen:
                        return
                if engine_mode == "poisson":
                    prep = self._get_prepared_donor(source_path, label=donor_label)
                    if prep is not None:
                        swapped_out, meta_out = synthesize_face_swap_prepared(
                            snap,
                            prep,
                            blend_mode=blend_mode,
                            smooth_skin=smooth_skin,
                            detect_max_side=640,
                            preserve_glasses=True,
                            glasses_mode="full",
                        )
                        from imageguard.forensics.ml.face_detect import (
                            detect_primary_face_details,
                        )

                        det_p = detect_primary_face_details(snap, 640)
                        if det_p is not None:
                            new_pts = np.asarray(det_p[2], dtype=np.float32)
                elif use_rt:
                    rt = self._get_realtime_swapper(
                        source_path, goal=swap_goal, fast=use_rt, restore=restore
                    )
                    with self._cam_frame_lock:
                        newest = self._cam_latest_frame
                        newest_seq = self._cam_frame_seq
                    if newest is not None:
                        snap = newest
                    mesh = None
                    face_detection = None
                    with self._det_lock:
                        observation = self._live_mesh_latest
                        det_observation = self._det_latest
                    if observation is not None and 0 <= newest_seq - observation[0] <= 1:
                        mesh_seq, snap, mesh = observation
                        if (
                            det_observation is not None
                            and det_observation[0] == mesh_seq
                            and det_observation[1] is snap
                        ):
                            face_detection = det_observation[2]
                    # Inference can start before the preview consumes this
                    # capture. Skip it if the preview schedules it again.
                    with self._live_neural_lock:
                        if gen_now != self._live_swap_gen or snap is self._live_neural_last_input:
                            return
                        self._live_neural_last_input = snap
                    # The live compositor already renders the aligned crop on
                    # a newer camera frame, so it doesn't need a first RGB paste.
                    swapped_out, meta_out = (
                        rt.swap(
                            snap, crop_only=True, mesh_landmarks=mesh,
                            face_detection=face_detection,
                        )
                        if mesh is not None
                        else rt.swap(snap, crop_only=True)
                    )
                    if swapped_out is not None and mesh is not None:
                        from imageguard.evaluation.face_mesh import mesh_anchors

                        meta_out["mesh_landmarks"] = mesh
                        new_pts = mesh_anchors(mesh)
                    if swapped_out is None:
                        gate_r = meta_out.get("gate_reason")
                        if gate_r and gate_r not in ("ok", "no_mask"):
                            err_msg = (
                                "Hãy nhìn thẳng hơn và giữ mặt đủ sáng để gắn mặt ổn định."
                                if gate_r in ("yaw", "yaw+occlusion", "small_face")
                                else ""
                            )
                else:
                    swapper, prepared, _boost = self._get_neural_swapper_and_source(
                        source_path, goal=swap_goal
                    )
                    swapped_out, meta_out = swapper.swap(
                        snap, prepared, boost=1, landmark_filter=euro
                    )
                if swapped_out is not None and new_pts is None and meta_out.get("landmarks"):
                    new_pts = np.asarray(meta_out["landmarks"], dtype=np.float32)
                raw_m = meta_out.get("maskf") if swapped_out is not None else None
                if isinstance(raw_m, np.ndarray) and raw_m.shape[:2] == snap.shape[:2]:
                    new_mask = raw_m
            except Exception as exc:  # noqa: BLE001 - không làm đơ luồng live
                err_msg = str(exc)
            finally:
                with self._live_neural_lock:
                    if (
                        not self._closed
                        and self._live_running.is_set()
                        and gen_now == self._live_swap_gen
                    ):
                        if swapped_out is not None:
                            self._live_neural_result = swapped_out
                            self._live_neural_mask = new_mask
                            self._live_neural_prev_pts = new_pts
                            self._live_neural_meta = meta_out
                            self._live_swap_fresh = True
                        self._live_neural_error = err_msg

        with self._live_neural_lock:
            if self._closed or gen_now != self._live_swap_gen or not self._live_running.is_set():
                return
            self._live_neural_pending = _run
            if self._live_neural_busy:
                return
            self._live_neural_busy = True
            self._live_neural_thread = threading.Thread(
                target=self._run_live_neural_worker, name="LiveNeuralSwapWorker", daemon=True
            )
            self._live_neural_thread.start()

    def _run_live_neural_worker(self) -> None:
        while True:
            with self._live_neural_lock:
                pending = self._live_neural_pending
                self._live_neural_pending = None
                if pending is None or self._closed or not self._live_running.is_set():
                    self._live_neural_busy = False
                    return
            pending()

    def _live_realtime_fast(self) -> bool:
        """Chế độ 'Nhanh' cho live viewfinder: HyperSwap-256 + mask XSeg + pha Laplacian
        (~2 fps cập nhật mặt trên CPU thay vì ~0,2 fps của pipeline đầy đủ). Mặc định bật;
        tắt để dùng pipeline đầy đủ khi cần chất lượng tối đa (F5/F9 luôn dùng pipeline đầy đủ)."""
        cb = getattr(self, "chk_live_fast", None)
        return bool(cb.isChecked()) if cb is not None else True

    def _live_restore_enabled(self) -> bool:
        """Có chạy GFPGAN phục hồi mặt theo nhịp trong luồng live không."""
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
            )
        return self._live_comp

    def _get_realtime_swapper(
        self,
        source_path: Path,
        *,
        goal: str | None = None,
        fast: bool | None = None,
        restore: bool | None = None,
    ):
        from imageguard.evaluation.neural_swap import (
            hyperswap_available,
            neural_swap_error,
        )

        eff_goal = goal or self._selected_swap_goal()
        # Ở luồng live nhanh trên CPU, HyperSwap-1c-256 nhanh hơn InSwapper 3x và cho
        # độ phân giải mặt 256x256 sắc nét hơn; chỉ giữ FaceDancer nếu user chọn riêng.
        fast_on = self._live_realtime_fast() if fast is None else fast
        if fast_on and eff_goal in ("identity", "reconstruction"):
            want_model = "hyperswap" if hyperswap_available() else "inswapper"
        else:
            goal_map = {
                "identity": "inswapper",
                "reconstruction": "hyperswap",
                "expression": "facedancer",
            }
            want_model = goal_map.get(eff_goal, "hyperswap")
        if neural_swap_error(want_model) is not None:
            want_model = "hyperswap" if want_model != "hyperswap" else "inswapper"
        restore_on = self._live_restore_enabled() if restore is None else restore
        cache_key = f"{want_model}:{source_path}:restore={restore_on}"
        with self._neural_cache_lock:
            rt = self._live_rt_swappers.get(cache_key)
            if rt is None:
                from imageguard.evaluation.realtime_swap import RealtimeFaceSwapper

                raw = np.fromfile(str(source_path), dtype=np.uint8)
                bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError("Không giải mã được tệp ảnh mặt nguồn.")
                rt = RealtimeFaceSwapper(
                    bgr,
                    model=want_model,
                    boost=1,
                    mask_every=10,
                    jump_frac=0.22,
                    use_xseg=True,
                    use_laplacian=True,
                    detect_max_side=480,
                    async_mask=True,
                    restore=restore_on,
                    restore_every=3,
                    max_reproj_px=5.5,
                    prefer_model_mask=(want_model == "hyperswap"),
                )
                self._live_rt_swappers[cache_key] = rt
        return rt

    def _apply_live_swap(
        self,
        frame: np.ndarray,
        det: tuple[Any, float, np.ndarray] | None = None,
        mesh: np.ndarray | None = None,
        mesh_current: bool = False,
    ) -> tuple[np.ndarray, str, bool]:
        if not self.chk_live_swap.isChecked():
            return frame, "", False
        donor_str = self.cmb_donor.currentData()
        engine = self._selected_engine()
        if not isinstance(donor_str, str) or not Path(donor_str).is_file():
            return frame, "Chưa chọn ảnh khuôn mặt nguồn hợp lệ.", False
        self._schedule_live_neural_swap(frame, Path(donor_str), engine_mode=engine)
        comp = self._live_compositor()
        with self._live_neural_lock:
            fresh = self._live_swap_fresh
            pts_new = self._live_neural_prev_pts
            mask_new = self._live_neural_mask
            swapped = self._live_neural_result
            meta = self._live_neural_meta
            self._live_swap_fresh = False
            err = self._live_neural_error
        if fresh and swapped is not None and pts_new is not None:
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
            )
        try:
            points = None if det is None else det[2]
            shown, state = (
                comp.composite(frame, points, mesh_landmarks=mesh, mesh_current=mesh_current)
                if mesh is not None
                else comp.composite(frame, points)
            )
        except Exception:  # noqa: BLE001 - tracker là tuỳ chọn, không làm đơ live
            shown, state = frame, "none"
        return shown, err, state == "pasted"

    def _det_worker(self, gen: int) -> None:
        """Run the selected detector off the Qt thread and publish frame-tagged results."""
        from imageguard.evaluation.face_mesh import FaceMeshTracker
        from imageguard.forensics.ml.face_detect import (
            detect_primary_face_details,
        )

        tracker = None
        mesh_failed = False
        last_seq = -1
        try:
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
                if frame is None or seq == last_seq:
                    continue
                last_seq = seq
                mesh_result = None
                if self._live_mesh_requested and not mesh_failed:
                    try:
                        if tracker is None:
                            tracker = FaceMeshTracker()
                        mesh_result = tracker.detect(frame)
                    except Exception:
                        mesh_failed = True
                        logging.getLogger(__name__).debug(
                            "MediaPipe tracker unavailable", exc_info=True
                        )
                if mesh_result is None:
                    try:
                        det = detect_primary_face_details(frame, 640)
                    except Exception:  # noqa: BLE001 - giữ luồng dò sống qua lỗi 1 khung
                        det = None
                else:
                    det = mesh_result[0]
                with self._det_lock:
                    if gen == self._live_open_gen:
                        self._det_latest = (seq, frame, det)
                        self._live_mesh_latest = (
                            (seq, frame, mesh_result[1]) if mesh_result is not None else None
                        )
                if gen == self._live_open_gen and not self._closed:
                    self._live_det_ready.emit(gen)
        finally:
            if tracker is not None:
                tracker.close()

    @Slot(int)
    def _on_live_det_ready(self, gen: int) -> None:
        if (
            not self._closed
            and self._live_running.is_set()
            and gen == self._live_open_gen
        ):
            self._on_live_tick()

    def _on_live_tick(self) -> None:
        if self._closed:
            self.stop_live_preview()
            return
        self._poll_virtual_camera()
        minimized = self.isMinimized()
        if minimized and not self.chk_virtual_cam.isChecked():
            return
        with self._cam_frame_lock:
            frame = self._cam_latest_frame
            seq = self._cam_frame_seq
        if frame is None:
            return

        now = time.perf_counter()
        swap_on = self.chk_live_swap.isChecked()
        self._live_mesh_requested = (
            swap_on and self._live_realtime_fast() and self._selected_engine() == "neural"
        )
        det = None
        mesh = None
        mesh_current = False
        with self._det_lock:
            observation = self._det_latest
            mesh_observation = self._live_mesh_latest if self._live_mesh_requested else None
        det_seq = observation[0] if observation is not None else -1
        is_det_refine = seq == self._live_processed_seq
        if is_det_refine and not (
            self._live_mesh_requested
            and det_seq == seq
            and self._live_rendered_det_seq < seq
        ):
            return
        if observation is not None:
            detected_seq, detected_frame, detected_face = observation
            frames_behind = seq - detected_seq
            if 0 <= frames_behind <= 3:
                det = detected_face
            if mesh_observation is not None and mesh_observation[0] == seq:
                mesh = mesh_observation[2]
                mesh_current = mesh_observation[1] is frame
            if swap_on and self._live_swap_ready and det is not None and frames_behind > 0:
                from imageguard.evaluation.tracker_compositor import (
                    track_face_translation,
                )

                bbox, conf, landmarks = det
                tracked = track_face_translation(detected_frame, frame, bbox, landmarks)
                if tracked is not None:
                    x, y, w, h = bbox
                    dx, dy = tracked[2] - landmarks[2]
                    det = ((round(x + dx), round(y + dy), w, h), conf, tracked)
                    if (
                        mesh_observation is not None
                        and mesh_observation[0] == detected_seq
                        and frames_behind == 1
                    ):
                        mesh = mesh_observation[2] + np.array([dx, dy], dtype=np.float32)

        self._live_processed_seq = seq
        if det_seq == seq:
            self._live_rendered_det_seq = seq
        self._last_raw_frame = frame
        if not is_det_refine:
            self._live_tick_count += 1
            dt = now - self._live_last_ts
            if self._live_last_ts > 0 and dt > 0:
                inst = 1.0 / dt
                self._live_fps = (
                    inst if self._live_fps <= 0 else 0.75 * self._live_fps + 0.25 * inst
                )
            self._live_last_ts = now

        hud_on = self.chk_hud.isChecked()
        if det is not None:
            self._live_face = (det[0], det[2])
        elif self._live_tick_count % 3 == 1:
            self._live_face = None

        rendered = (
            self._apply_live_swap(frame, det=det, mesh=mesh, mesh_current=mesh_current)
            if mesh is not None
            else self._apply_live_swap(frame, det=det)
        )
        display_bgr, self._swap_error_msg, self._live_swap_ready = rendered
        # Gửi bản đã gắn mặt (chưa vẽ HUD) lên virtual camera cho Meet.
        self._send_virtual_camera(display_bgr)
        if minimized:
            return

        refresh_telemetry = self._live_tick_count % 5 == 1
        if refresh_telemetry:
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
            self._live_telemetry_vals = (luma, clip_hi, sharp, warn)
        else:
            luma, clip_hi, sharp, warn = self._live_telemetry_vals
        banner_warn = warn or self._swap_error_msg
        if banner_warn:
            self.lbl_warning.setText(banner_warn)
            self.lbl_warning.show()
        else:
            self.lbl_warning.hide()

        if hud_on:
            bbox, lms = self._live_face if self._live_face is not None else (None, None)
            tag = "FACE-SWAP LIVE" if swap_on else "RAW CAMERA"
            status_line = (
                f"{tag} · {self._live_fps:.1f} FPS · "
                f"Sáng {luma:.0f}/255 · Nét {sharp:.0f}"
            )
            display_bgr = draw_live_hud(
                display_bgr,
                face_bbox=bbox,
                landmarks=lms,
                status_line=status_line,
                warning_line=warn,
            )

        self._set_pixmap_fit(self.lbl_live, display_bgr, 640, 480)
        if not refresh_telemetry:
            return
        face_state = "Có" if self._live_face else "Đang tìm"
        self.lbl_telemetry.setText(
            f"Thiết bị [{self._current_camera_index()}] · "
            f"{frame.shape[1]}×{frame.shape[0]} · {self._live_fps:.1f} FPS · "
            f"Luma: {luma:.1f}/255 · Bão hòa: {clip_hi:.1f}% · "
            f"Độ nét Laplacian: {sharp:.0f} · Khuôn mặt YuNet: {face_state}"
        )

    # --- Background tasks ---
    def _set_busy(self, busy: bool) -> None:
        for w in (
            self.cmb_camera,
            self.btn_refresh_cams,
            self.btn_live,
            self.btn_dual_demo,
            self.btn_cross_cam_demo,
            self.btn_compare,
            self.btn_screen_recap,
            self.btn_live_copymove,
            self.btn_burst_control,
            self.btn_browse_donor,
            self.cmb_burst_engine,
            self.spin_burst_frames,
        ):
            w.setEnabled(not busy)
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
        worker = _StudioWorker(op, task)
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
        ) -> dict[str, Any]:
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

            emit_prog(
                100, "Hoàn tất đối chứng khép kín giữa ảnh gốc và ảnh gắn Deepfake."
            )
            return {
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
        usb_idx = self._current_camera_index()
        if usb_idx == 0:
            usb_idx = 1
        self.stop_live_preview()
        self.progress.setValue(5)
        self.lbl_compare_status.setText(
            f"Đang chạy đối chứng tráo mặt 2 camera (Webcam 0 vs Camera {usb_idx})…"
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
                0,
                usb_idx,
                donor_bgr,
                out_dir,
                engine=engine,
                swap_goal=swap_goal,
                enhance=False,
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

    def run_dual_camera_capture(self) -> None:
        if self._worker is not None or self._closed:
            return
        self.stop_live_preview()
        usb_idx = self._current_camera_index()
        if usb_idx == 0:
            usb_idx = 1
        self.progress.setValue(10)
        self.lbl_compare_status.setText(
            f"Đang chụp đồng bộ 2 camera (Webcam 0 + Camera {usb_idx})…"
        )

        def _task(
            emit_prog: Callable[[int, str], None], cancel_ev: threading.Event
        ) -> dict[str, Any]:
            from imageguard.forensics.ml.multi_camera_forensics import (
                analyze_dual_camera_pair,
            )

            emit_prog(35, f"Đang thu khung hình đồng bộ Webcam 0 và Camera {usb_idx}…")
            dual_path = capture_dual_device_frames(0, usb_idx, out_dir=self._out_dir)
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
                left_label="Camera 0",
                right_label=f"Camera {usb_idx}",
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
            self.lbl_delta.setText(
                f"<b>Đối chiếu Đa Camera:</b> {v_txt} · ArcFace Cosine = "
                f"<b>{cos_txt}</b> · Nghi vấn cảm biến: "
                f"<b>{suspect_vi}</b>"
            )
            self.lbl_delta.show()
        self.lbl_compare_status.setText(
            f"Đã chụp ảnh Dual-Camera ({self._dual_result_path.name}). "
            "Đã chấm đối chiếu ArcFace + CFA/SRM 2 cảm biến; có thể mở vào Phân tích."
        )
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
                self._remember_results_dir(self._persist_closed_loop_pack(value))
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
            "Hoàn tất đối chứng tráo mặt 2 Camera — "
            f"bằng chứng lưu tại {out_dir.name}/."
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
            summary_parts.append(item_txt)
        if self.cmb_camera.count() == 0:
            self._populate_initial_cameras()
        else:
            pos = self.cmb_camera.findData(prev_idx)
            if pos >= 0:
                self.cmb_camera.setCurrentIndex(pos)
            elif len(active_indices) >= 1:
                self.cmb_camera.setCurrentIndex(0)
        self.cmb_camera.blockSignals(False)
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

    @staticmethod
    def _format_faceswap_delta(
        comp: dict[str, Any],
        by_orig: dict[str, AlgorithmResult],
        by_fake: dict[str, AlgorithmResult],
        v0: str,
        v1: str,
    ) -> str:
        parts: list[str] = []
        p_orig, p_fake = (
            by_orig.get("deepfake_physics"),
            by_fake.get("deepfake_physics"),
        )
        if p_orig and p_orig.score is not None and p_fake and p_fake.score is not None:
            p_delta = float(p_fake.score) - float(p_orig.score)
            parts.append(
                f"<b>Physics CFA/SRM:</b> {p_orig.score:.3f} → {p_fake.score:.3f} "
                f"(Δ = {p_delta:+.3f})".replace(".", ",")
            )
        m_orig = by_orig.get("deepfake_ensemble")
        m_fake = by_fake.get("deepfake_ensemble")
        if m_orig and m_orig.score is not None and m_fake and m_fake.score is not None:
            delta = float(m_fake.score) - float(m_orig.score)
            parts.append(
                f"Ensemble: {m_orig.score:.4f} → {m_fake.score:.4f} "
                f"(Δ = {delta:+.4f})".replace(".", ",")
            )
        fit = comp.get("fit_metrics") or {}
        if fit.get("cos_src") is not None:
            ct = fit.get("cos_tgt")
            ct_s = "—" if ct is None else f"{ct:.3f}".replace(".", ",")
            drift_s = (
                f" · Drift {fit['drift_px']:.1f}px".replace(".", ",")
                if fit.get("drift_px") is not None
                else ""
            )
            glass_s = (
                " · Giữ gọng kính"
                if fit.get("glasses_rim_preserved")
                or fit.get("glasses_frame_preserved")
                else ""
            )
            parts.append(
                f"Khớp mặt ArcFace: cos_src={fit['cos_src']:.3f}".replace(".", ",")
                + f" / cos_tgt={ct_s}{drift_s}{glass_s}"
            )
        area_frac = float(comp["swap_meta"].get("mask_area_frac", 0.0)) * 100.0
        parts.append(
            f"Vùng ghép: {area_frac:.1f}%".replace(".", ",")
            + f" · Trạng thái: {v0} → {v1}"
        )
        return " · ".join(parts)

    def _refresh_pair_compare_view(self, comp: dict[str, Any], mode: str) -> None:
        orig_bgr: np.ndarray = comp["orig_bgr"]
        fake_bgr: np.ndarray = comp["fake_bgr"]
        orig_report: ForensicReport = comp["orig_report"]
        fake_report: ForensicReport = comp["fake_report"]
        self.lbl_orig_head.setText("<b>1. Ảnh gốc từ Camera</b>")
        self.lbl_fake_head.setText(
            "<b>2. Ảnh sau nhân bản Copy-Move</b>"
            if mode == "copymove"
            else "<b>2. Ảnh sau gắn Deepfake</b>"
        )

        self._set_pixmap_fit(self.lbl_orig_thumb, orig_bgr, 240, 170)
        by_fake = _method_map(fake_report)
        by_orig = _method_map(orig_report)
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

        v0 = strings.VERDICT_LABEL.get(
            orig_report.overall_verdict.value, orig_report.overall_verdict.value
        )
        v1 = strings.VERDICT_LABEL.get(
            fake_report.overall_verdict.value, fake_report.overall_verdict.value
        )
        if mode == "copymove":
            kp0 = _fmt_score(by_orig.get("copy_move_keypoint"))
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
            self.lbl_delta.setText(
                self._format_faceswap_delta(comp, by_orig, by_fake, v0, v1)
            )
        self.lbl_delta.show()

    def _persist_closed_loop_pack(self, comp: dict[str, Any]) -> Path:
        """Ghi plate, Markdown và JSON của F5 vào một thư mục bằng chứng."""
        folder = data_root() / "camera_demo" / "closed_loop"
        folder.mkdir(parents=True, exist_ok=True)
        plate = self._build_compare_plate_image(comp, "faceswap")
        ok, buf = cv2.imencode(".png", plate)
        if not ok:
            raise RuntimeError("Không mã hóa được plate đối chứng F5.")
        plate_name = "closed_loop_plate.png"
        (folder / plate_name).write_bytes(buf.tobytes())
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
            "# Đối chứng khép kín F5 — ảnh gốc và ảnh gắn mặt",
            "",
            "## Ảnh gốc",
            "",
            *_score_lines(orig_report, mode="faceswap"),
            "",
            "## Ảnh sau gắn Deepfake",
            "",
            *_score_lines(fake_report, mode="faceswap"),
            "",
        ]
        fit = comp.get("fit_metrics") or {}
        if fit.get("cos_src") is not None:
            lines.append(f"- ArcFace cos_src: {fit['cos_src']}")
        lines.append("")
        (folder / "closed_loop.md").write_text("\n".join(lines), encoding="utf-8")
        (folder / "closed_loop.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        return folder

    def _remember_results_dir(self, folder: Path | str | None) -> None:
        """Ghi nhớ thư mục Plate/Markdown/JSON và bật nút mở."""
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
            return
        heat = self._heatmap_view(orig, fake, report)
        mode = str(self.cmb_curtain.currentData() or "orig_fake")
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

    def _set_pixmap_fit(
        self,
        label: QLabel,
        bgr: np.ndarray,
        max_w: int,
        max_h: int,
        *,
        smooth: bool = True,
    ) -> None:
        pix = ndarray_to_qpixmap(bgr)
        if pix.isNull():
            return
        if label.isVisible() and label.width() > 8 and label.height() > 8:
            target_w = max(1, min(label.width() - 4, max_w * 2))
            target_h = max(1, min(label.height() - 4, max_h * 2))
        else:
            target_w = max_w
            target_h = max_h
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

    def _build_compare_plate_image(self, comp: dict[str, Any], mode: str) -> np.ndarray:
        orig_report: ForensicReport = comp["orig_report"]
        fake_report: ForensicReport = comp["fake_report"]
        mask = (
            _extract_primary_mask(fake_report, mode=mode)
            if self.chk_show_mask.isChecked()
            else None
        )
        title = (
            "ImageGuard Forensics — Đối chứng Khép kín (Ảnh gốc vs Copy-Move Camera)"
            if mode == "copymove"
            else "ImageGuard Forensics — Đối chứng Khép kín (Ảnh gốc vs Gắn Deepfake)"
        )
        by_o, by_f = _method_map(orig_report), _method_map(fake_report)
        phys_hm = self._extract_physics_heatmap(by_f) if mode == "faceswap" else None
        metric_bars = (
            [
                (
                    lbl,
                    by_o[k].score if k in by_o else None,
                    by_f[k].score if k in by_f else None,
                )
                for k, lbl in _PLATE_BAR_SHORT
                if k in by_o or k in by_f
            ]
            if mode == "faceswap"
            else None
        )
        return render_before_after_comparison_plate(
            comp["orig_bgr"],
            comp["fake_bgr"],
            _score_lines(orig_report, mode=mode),
            _score_lines(fake_report, mode=mode),
            swapped_mask=mask,
            donor_bgr=comp.get("donor_bgr"),
            heatmap=phys_hm,
            fit_metrics=comp.get("fit_metrics"),
            metric_bars=metric_bars,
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
        plate = self._build_compare_plate_image(comp, self._compare_mode)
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
        self._live_running.clear()
        if self._worker is not None:
            self._worker.cancelled.set()
        self.stop_live_preview()
        self._pool.waitForDone(3000)
        self._vcam_pool.waitForDone(3000)
        with self._live_neural_lock:
            thread = self._live_neural_thread
            self._live_neural_thread = None
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=3.0)
        with self._neural_cache_lock:
            rt_swappers = list(self._live_rt_swappers.values())
            self._live_rt_swappers.clear()
            self._neural_swappers.clear()
            self._neural_donor_cache.clear()
        for rt in rt_swappers:
            close_fn = getattr(rt, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    logging.getLogger(__name__).debug(
                        "realtime swapper close ignored", exc_info=True
                    )
        if rt_swappers:
            try:
                from imageguard.evaluation.neural_swap import unload_swap_sessions

                unload_swap_sessions()
            except Exception:
                logging.getLogger(__name__).debug(
                    "unload_swap_sessions ignored on shutdown", exc_info=True
                )

    def done(self, result: int) -> None:
        self._shutdown_workers()
        self._cleanup_unselected_temp_paths()
        super().done(result)

    def reject(self) -> None:
        self._shutdown_workers()
        super().reject()

    def closeEvent(self, event) -> None:
        self._shutdown_workers()
        self._cleanup_unselected_temp_paths()
        super().closeEvent(event)
