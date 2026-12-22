"""SampleGeneratorDialog — tạo nhanh ảnh mẫu tổng hợp phục vụ demo/kiểm thử đồ án."""

from __future__ import annotations

import secrets
import threading
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from imageguard.core.paths import data_root
from imageguard.evaluation.face_swap_demo import (
    default_demo_face_paths,
    synthesize_face_swap_file,
)
from imageguard.evaluation.live_tamper_demo import synthesize_live_copymove_file
from imageguard.ui import strings
from imageguard.ui.error_redaction import redact_paths_in_message
from imageguard.ui.method_presets import (
    DEMO_COPYMOVE_METHODS,
    DEMO_DEEPFAKE_METHODS,
    DEMO_SPLICING_METHODS,
)

DEFAULT_DEMO_DIR = data_root() / "demo_samples"
_ACTIVE_FACESWAP_WORKERS: dict[int, object] = {}


def _default_sample_face_start_dir(kind: str = "faceswap") -> str:
    """Chọn thư mục ảnh mẫu mặc định theo kịch bản tạo mẫu."""
    root = data_root()
    if kind == "live_copymove":
        candidates = (
            root / "bo_mau_chuan" / "01_copy_move_comofod",
            root / "comofod_examples",
            root / "bo_mau_chuan" / "07_anh_goc_chan_dung",
            root / "demo_output" / "sources",
        )
    else:
        candidates = (
            root / "bo_mau_chuan" / "07_anh_goc_chan_dung",
            root / "demo_output" / "sources",
            root / "bo_mau_chuan" / "01_copy_move_comofod",
        )
    for candidate in candidates:
        if candidate.is_dir():
            return str(candidate.resolve())
    return ""

_DEMO_SPECS: dict[str, tuple[str, list[str]]] = {
    "copymove": (
        "Ảnh kết cấu đa tần số 256×256 có vùng 68×68 được sao chép và dán dịch vị trí.",
        list(DEMO_COPYMOVE_METHODS),
    ),
    "splicing": (
        (
            "Ảnh ghép vùng 256×256 tạo chênh lệch nhiễu cảm biến rõ rệt "
            "giữa vùng ghép và nền."
        ),
        list(DEMO_SPLICING_METHODS),
    ),
    "deepfake": (
        (
            "Khung hình 320×320 mô phỏng khuôn mặt da (YCrCb/HSV) bị làm mịn "
            "mất lỗ chân lông kèm dấu vết tuần hoàn FFT."
        ),
        list(DEMO_DEEPFAKE_METHODS),
    ),
    "clean": (
        (
            "Ảnh đối chứng sạch 256×256 có nhiễu cảm biến đồng nhất tự nhiên "
            "— không có can thiệp."
        ),
        ["keypoint", "block", "ela", "deepfake"],
    ),
    "jpeg": (
        "Ảnh JPEG mô phỏng có một vùng đã qua nén mạnh hơn phần nền.",
        ["ela", "noise", "splicing"],
    ),
    "faceswap": (
        strings.DEMO_FACESWAP_DESC,
        list(DEMO_DEEPFAKE_METHODS),
    ),
    "live_copymove": (
        strings.DEMO_LIVE_COPYMOVE_DESC,
        list(DEMO_COPYMOVE_METHODS),
    ),
}


def render_demo_sample(kind: str) -> np.ndarray:
    """Dựng ảnh mẫu tổng hợp để dùng chung cho bản xem thử và tệp được chọn."""
    if kind not in _DEMO_SPECS:
        raise ValueError(f"Loại mẫu không hợp lệ: {kind!r}")

    rng = np.random.default_rng(20261113)

    if kind == "copymove":
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
        base = np.zeros((256, 256, 3), dtype=np.float32)
        base[:, :, 0] = (
            115
            + 45 * np.sin(xx / 7.5) * np.cos(yy / 9.0)
            + 22 * np.sin((xx + yy) / 5.0)
        )
        base[:, :, 1] = 128 + 42 * np.cos(xx / 6.0) * np.sin(yy / 8.0)
        base[:, :, 2] = 120 + 38 * np.sin((xx - yy) / 6.5)
        base += rng.normal(0.0, 6.0, base.shape).astype(np.float32)
        img = np.clip(base, 0, 255).astype(np.uint8)
        # Vẽ thêm chi tiết đa góc cạnh trong vùng nguồn để keypoint & DCT bắt chuẩn.
        cv2.circle(img, (68, 68), 22, (230, 195, 65), -1)
        cv2.rectangle(img, (44, 48), (88, 90), (45, 75, 220), 2)
        cv2.line(img, (40, 96), (98, 42), (245, 245, 245), 2)
        patch = img[36:104, 36:104].copy()
        img[142:210, 142:210] = patch

    elif kind == "splicing":
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
        bg = np.clip(
            122
            + 25 * np.sin(xx / 18.0)[:, :, None]
            + rng.normal(0.0, 15.0, (256, 256, 3)),
            0,
            255,
        ).astype(np.uint8)
        patch = np.clip(
            136
            + 18 * np.cos(yy[64:192, 64:192] / 14.0)[:, :, None]
            + rng.normal(0.0, 1.2, (128, 128, 3)),
            0,
            255,
        ).astype(np.uint8)
        bg[64:192, 64:192] = patch
        img = bg

    elif kind == "deepfake":
        img = np.clip(
            96 + rng.normal(0.0, 14.0, (320, 320, 3)),
            0,
            255,
        ).astype(np.uint8)
        img[:, :, 0] = np.clip(
            img[:, :, 0].astype(np.int16) + 32,
            0,
            255,
        ).astype(np.uint8)
        face_mask = np.zeros((320, 320), dtype=np.uint8)
        cv2.ellipse(face_mask, (175, 136), (58, 74), 0, 0, 360, 255, -1)
        face_patch = np.zeros((320, 320, 3), dtype=np.float32)
        face_patch[:, :] = np.array([135.0, 168.0, 215.0], dtype=np.float32)
        cv2.circle(face_patch, (152, 118), 11, (55.0, 75.0, 105.0), -1)
        cv2.circle(face_patch, (198, 118), 11, (55.0, 75.0, 105.0), -1)
        cv2.ellipse(face_patch, (175, 166), (20, 8), 0, 0, 180, (95.0, 105.0, 155.0), 2)
        face_patch = cv2.GaussianBlur(face_patch, (15, 15), 4.5)
        yy, xx = np.mgrid[0:320, 0:320].astype(np.float32)
        grid = 10.0 * np.cos(2.0 * np.pi * xx / 3.0) * np.cos(2.0 * np.pi * yy / 3.0)
        face_patch += grid[:, :, None]
        m = face_mask > 0
        img[m] = np.clip(face_patch[m], 0, 255).astype(np.uint8)

    elif kind == "jpeg":
        img = render_demo_sample("clean")
        region = img[64:192, 64:192]
        ok, compressed = cv2.imencode(".jpg", region, [cv2.IMWRITE_JPEG_QUALITY, 30])
        if not ok:
            raise RuntimeError("Không tạo được vùng nén JPEG.")
        decoded = cv2.imdecode(compressed, cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError("Không đọc được vùng nén JPEG.")
        region[:] = decoded

    else:  # clean
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
        base = np.zeros((256, 256, 3), dtype=np.float32)
        base[:, :, 0] = 105 + 32 * np.sin(xx / 24.0) * np.cos(yy / 20.0)
        base[:, :, 1] = 128 + 26 * np.cos(xx / 19.0)
        base[:, :, 2] = 135 + 24 * np.sin(yy / 22.0)
        base += rng.normal(0.0, 11.0, base.shape).astype(np.float32)
        img = np.clip(base, 0, 255).astype(np.uint8)

    return img


def generate_demo_sample(
    kind: str,
    out_dir: Path | None = None,
) -> tuple[Path, list[str]]:
    """Lưu ảnh mẫu và trả về đường dẫn cùng các phương pháp được gợi ý."""
    img = render_demo_sample(kind)
    extension = ".jpg" if kind == "jpeg" else ".png"
    ok, buf = cv2.imencode(extension, img)
    if not ok:
        raise RuntimeError("Không tạo được tệp ảnh mẫu.")
    target_dir = Path(out_dir) if out_dir is not None else data_root() / "demo_samples"
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"demo_{kind}_{secrets.token_hex(4)}{extension}"
    out_path.write_bytes(buf.tobytes())
    return out_path, list(_DEMO_SPECS[kind][1])


def _run_faceswap_synthesis(
    target_path: Path,
    source_path: Path,
    out_dir: Path,
    blend_mode: str,
    mode_param: object,
    cancel: threading.Event,
) -> Path | None:
    """Chạy tổng hợp Face-Swap (neural hoặc cổ điển) trên luồng nền."""
    if cancel.is_set():
        return None
    if blend_mode == "neural":
        from imageguard.evaluation.swap_goals import build_swapper

        t_bgr = cv2.imdecode(
            np.fromfile(str(target_path), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        s_bgr = cv2.imdecode(
            np.fromfile(str(source_path), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        if t_bgr is None or s_bgr is None:
            raise ValueError("Không giải mã được tệp ảnh đích/nguồn.")
        if cancel.is_set():
            return None
        swapper, boost = build_swapper(str(mode_param), allow_fallback=True)
        prepared = swapper.prepare_source(s_bgr)
        if cancel.is_set():
            return None
        swapped, _meta = swapper.swap(t_bgr, prepared, boost=boost, enhance=False)
        if cancel.is_set():
            return None
        ok, buf = cv2.imencode(".png", swapped)
        if not ok:
            raise ValueError("Không mã hóa được tệp PNG kết quả ghép mặt.")
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"demo_faceswap_{secrets.token_hex(4)}.png"
        path.write_bytes(buf.tobytes())
        return path

    path, _meta = synthesize_face_swap_file(
        target_path,
        source_path,
        out_dir,
        blend_mode=blend_mode,
        smooth_skin=bool(mode_param),
        preserve_glasses=True,
        glasses_mode="full",
    )
    if cancel.is_set():
        path.unlink(missing_ok=True)
        return None
    return path


class _SampleFaceSwapSignals(QObject):
    finished = Signal(object)  # Path
    failed = Signal(str)
    cancelled = Signal()


class _SampleFaceSwapWorker(QRunnable):
    """Chạy tổng hợp Face-Swap trên QThreadPool để không khóa giao diện Qt."""

    def __init__(
        self,
        target_path: Path,
        source_path: Path,
        out_dir: Path,
        blend_mode: str,
        mode_param: object,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self._target = target_path
        self._source = source_path
        self._out_dir = out_dir
        self._blend_mode = blend_mode
        self._mode_param = mode_param
        self.cancelled = threading.Event()
        self.signals = _SampleFaceSwapSignals()

    def cancel(self) -> None:
        self.cancelled.set()

    def run(self) -> None:
        try:
            self._run_worker()
        finally:
            _ACTIVE_FACESWAP_WORKERS.pop(id(self), None)

    def _run_worker(self) -> None:
        try:
            out_path = _run_faceswap_synthesis(
                self._target,
                self._source,
                self._out_dir,
                self._blend_mode,
                self._mode_param,
                self.cancelled,
            )
        except Exception as exc:  # noqa: BLE001 - không để lỗi (vd cv2.error) kẹt UI
            if self.cancelled.is_set():
                self.signals.cancelled.emit()
            else:
                self.signals.failed.emit(redact_paths_in_message(str(exc)))
            return
        if self.cancelled.is_set():
            if isinstance(out_path, Path):
                out_path.unlink(missing_ok=True)
            self.signals.cancelled.emit()
            return
        if out_path is not None:
            self.signals.finished.emit(out_path)
        else:
            self.signals.cancelled.emit()


class SampleGeneratorDialog(QDialog):
    """Hộp thoại chọn và sinh nhanh ảnh mẫu phục vụ trình diễn đồ án."""

    def __init__(
        self,
        parent=None,
        *,
        out_dir: Path | None = None,
        current_target_path: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._out_dir = (
            Path(out_dir) if out_dir is not None else data_root() / "demo_samples"
        )
        self._current_target_path = (
            Path(current_target_path) if current_target_path is not None else None
        )
        self.generated_path: Path | None = None
        self.recommended_methods: list[str] = []
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._worker: _SampleFaceSwapWorker | None = None
        self._closed = False
        self.setWindowTitle(strings.DEMO_DIALOG_TITLE)
        self.setMinimumWidth(540)
        self.resize(680, 320)
        self._build()

    def _build(self) -> None:
        lay = QVBoxLayout(self)

        self.rad_copymove = QRadioButton(
            "1. Mẫu Copy-Move (sao chép vùng SIFT / Block DCT)"
        )
        self.rad_splicing = QRadioButton(
            "2. Mẫu Ghép vùng Splicing (lệch nhiễu cảm biến cục bộ)"
        )
        self.rad_deepfake = QRadioButton(
            "3. Mẫu Tín hiệu Deepfake / AI (làm mịn khuôn mặt & lưới FFT)"
        )
        self.rad_clean = QRadioButton(
            "4. Ảnh sạch đối chứng (nhiễu đồng nhất tự nhiên)"
        )
        self.rad_jpeg = QRadioButton(
            "5. Mẫu ảnh JPEG (vùng nén khác nền — kiểm tra ELA/Noise/Splicing)"
        )
        self.rad_faceswap = QRadioButton(strings.DEMO_FACESWAP_RADIO)
        self.rad_live_copymove = QRadioButton(strings.DEMO_LIVE_COPYMOVE_RADIO)
        self.rad_copymove.setChecked(True)

        self._radios = (
            ("copymove", self.rad_copymove),
            ("splicing", self.rad_splicing),
            ("deepfake", self.rad_deepfake),
            ("clean", self.rad_clean),
            ("jpeg", self.rad_jpeg),
            ("faceswap", self.rad_faceswap),
            ("live_copymove", self.rad_live_copymove),
        )
        for key, rad in self._radios:
            desc, methods = _DEMO_SPECS[key]
            rad.setMinimumWidth(0)
            rad.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            rad.setToolTip(f"{desc}\nPhương pháp gợi ý: {', '.join(methods)}")
            rad.setAccessibleDescription(desc)
            rad.toggled.connect(self._update_options)
            lay.addWidget(rad)

        self.faceswap_box = self._build_faceswap_box()
        lay.addWidget(self.faceswap_box)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.hide()
        lay.addWidget(self.progress_bar)

        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("color:#1d4ed8;")
        self.lbl_status.hide()
        lay.addWidget(self.lbl_status)

        self.lbl_err = QLabel("")
        self.lbl_err.setWordWrap(True)
        self.lbl_err.setStyleSheet("color:#b91c1c;")
        self.lbl_err.hide()
        lay.addWidget(self.lbl_err)

        self._update_options()

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.btn_create = QPushButton("Tạo & Mở vào Phân tích")
        self.btn_create.clicked.connect(self.create_now)
        self.btn_cancel = QPushButton(strings.BTN_CANCEL)
        self.btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_create)
        btn_row.addWidget(self.btn_cancel)
        lay.addLayout(btn_row)

    def _build_faceswap_box(self) -> QFrame:
        box = QFrame()
        box.setFrameShape(QFrame.Shape.StyledPanel)
        fs_lay = QVBoxLayout(box)

        default_target, default_source = default_demo_face_paths()
        init_target = (
            str(self._current_target_path)
            if self._current_target_path is not None
            and self._current_target_path.is_file()
            else (str(default_target) if default_target is not None else "")
        )
        init_source = str(default_source) if default_source is not None else ""

        t_row = QHBoxLayout()
        t_row.addWidget(QLabel(strings.DEMO_FACESWAP_TARGET_LBL))
        self.txt_fs_target = QLineEdit(init_target)
        self.btn_fs_target = QPushButton(strings.DEMO_FACESWAP_BTN_BROWSE)
        self.btn_fs_target.clicked.connect(self._pick_fs_target)
        t_row.addWidget(self.txt_fs_target, 1)
        t_row.addWidget(self.btn_fs_target)
        fs_lay.addLayout(t_row)

        self.faceswap_extra = QWidget()
        extra_lay = QVBoxLayout(self.faceswap_extra)
        extra_lay.setContentsMargins(0, 0, 0, 0)

        s_row = QHBoxLayout()
        s_row.addWidget(QLabel(strings.DEMO_FACESWAP_SOURCE_LBL))
        self.txt_fs_source = QLineEdit(init_source)
        self.btn_fs_source = QPushButton(strings.DEMO_FACESWAP_BTN_BROWSE)
        self.btn_fs_source.clicked.connect(self._pick_fs_source)
        s_row.addWidget(self.txt_fs_source, 1)
        s_row.addWidget(self.btn_fs_source)
        extra_lay.addLayout(s_row)

        m_row = QHBoxLayout()
        m_row.addWidget(QLabel(strings.DEMO_FACESWAP_BLEND_LBL))
        self.cmb_fs_mode = QComboBox()
        from imageguard.evaluation.neural_swap import neural_swap_error

        if neural_swap_error() is None:
            self.cmb_fs_mode.addItem(
                "Neural AI — Khớp mặt tối đa (InSwapper-128 + BiSeNet)",
                ("neural", "identity"),
            )
            self.cmb_fs_mode.addItem(
                "Neural AI — Tái tạo nét cao (HyperSwap-256 + BiSeNet)",
                ("neural", "reconstruction"),
            )
        self.cmb_fs_mode.addItem(
            "Poisson Seamless + Làm mịn da + Giữ kính", ("poisson", True)
        )
        self.cmb_fs_mode.addItem(
            "Poisson Seamless Clone (Ghép chuẩn)", ("poisson", False)
        )
        self.cmb_fs_mode.addItem(
            "Hòa trộn biên mềm (Feathered Blend)", ("feather", False)
        )
        m_row.addWidget(self.cmb_fs_mode, 1)
        extra_lay.addLayout(m_row)
        fs_lay.addWidget(self.faceswap_extra)
        return box

    def _pick_fs_target(self, _checked: bool = False) -> None:
        self._pick_face_file(self.txt_fs_target)

    def _pick_fs_source(self, _checked: bool = False) -> None:
        self._pick_face_file(self.txt_fs_source)

    def _pick_face_file(self, line_edit: QLineEdit) -> None:
        start = line_edit.text().strip() or _default_sample_face_start_dir(
            self._selected_kind()
        )
        selected, _ = QFileDialog.getOpenFileName(
            self,
            strings.DEMO_DIALOG_TITLE,
            start,
            "Ảnh (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if selected:
            line_edit.setText(selected)

    def _selected_kind(self) -> str:
        for key, rad in self._radios:
            if rad.isChecked():
                return key
        return "copymove"

    def _update_options(self) -> None:
        key = self._selected_kind()
        self.faceswap_box.setVisible(key in ("faceswap", "live_copymove"))
        self.faceswap_extra.setVisible(key == "faceswap")
        if hasattr(self, "lbl_err"):
            self.lbl_err.hide()

    def _set_busy(self, busy: bool, status_text: str = "") -> None:
        self.btn_create.setEnabled(not busy)
        for _k, rad in self._radios:
            rad.setEnabled(not busy)
        self.txt_fs_target.setEnabled(not busy)
        self.btn_fs_target.setEnabled(not busy)
        self.txt_fs_source.setEnabled(not busy)
        self.btn_fs_source.setEnabled(not busy)
        self.cmb_fs_mode.setEnabled(not busy)
        self.progress_bar.setVisible(busy)
        if busy and status_text:
            self.lbl_status.setText(status_text)
            self.lbl_status.show()
        else:
            self.lbl_status.hide()

    def _start_faceswap_worker(
        self,
        target_str: str,
        source_str: str,
        blend_mode: str,
        mode_param: object,
    ) -> None:
        self.lbl_err.hide()
        status = (
            "Đang tổng hợp gắn mặt Neural AI trên nền (không khóa giao diện)…"
            if blend_mode == "neural"
            else "Đang tổng hợp gắn mặt Deepfake trên nền…"
        )
        self._set_busy(True, status)
        worker = _SampleFaceSwapWorker(
            Path(target_str),
            Path(source_str),
            self._out_dir,
            blend_mode,
            mode_param,
        )
        self._worker = worker
        worker.signals.finished.connect(self._on_faceswap_done)
        worker.signals.failed.connect(self._on_faceswap_failed)
        worker.signals.cancelled.connect(self._on_faceswap_cancelled)
        _ACTIVE_FACESWAP_WORKERS[id(worker)] = worker
        self._pool.start(worker)

    @Slot(object)
    def _on_faceswap_done(self, path_obj: object) -> None:
        worker = self._worker
        self._worker = None
        if self._closed or worker is None or worker.cancelled.is_set():
            if isinstance(path_obj, Path):
                path_obj.unlink(missing_ok=True)
            return
        self._set_busy(False)
        self.generated_path = Path(path_obj)
        self.recommended_methods = list(DEMO_DEEPFAKE_METHODS)
        self.accept()

    @Slot(str)
    def _on_faceswap_failed(self, message: str) -> None:
        worker = self._worker
        self._worker = None
        if self._closed or worker is None or worker.cancelled.is_set():
            return
        self._set_busy(False)
        self.lbl_err.setText(message)
        self.lbl_err.show()

    @Slot()
    def _on_faceswap_cancelled(self) -> None:
        self._worker = None
        if not self._closed:
            self._set_busy(False)

    def _cancel_active_worker(self) -> None:
        if self._worker is not None:
            self._worker.cancel()

    def showEvent(self, event) -> None:
        self._closed = False
        super().showEvent(event)

    def create_now(self) -> None:
        if self._worker is not None:
            return
        key = self._selected_kind()
        if key == "live_copymove":
            target_str = self.txt_fs_target.text().strip()
            if not target_str:
                self.lbl_err.setText("Vui lòng chọn ảnh nền để tạo Copy-Move.")
                self.lbl_err.show()
                return
            try:
                path, _meta = synthesize_live_copymove_file(
                    Path(target_str),
                    self._out_dir,
                )
            except (OSError, ValueError) as exc:
                self.lbl_err.setText(redact_paths_in_message(str(exc)))
                self.lbl_err.show()
                return
            self.generated_path = path
            self.recommended_methods = list(DEMO_COPYMOVE_METHODS)
            self.accept()
            return
        if key == "faceswap":
            target_str = self.txt_fs_target.text().strip()
            source_str = self.txt_fs_source.text().strip()
            if not target_str or not source_str:
                self.lbl_err.setText(strings.DEMO_FACESWAP_ERR_EMPTY)
                self.lbl_err.show()
                return
            blend_mode, mode_param = self.cmb_fs_mode.currentData()
            self._start_faceswap_worker(target_str, source_str, blend_mode, mode_param)
            return

        path, methods = generate_demo_sample(key, self._out_dir)
        self.generated_path = path
        self.recommended_methods = methods
        self.accept()

    def reject(self) -> None:
        self._closed = True
        self._cancel_active_worker()
        super().reject()

    def done(self, result: int) -> None:
        self._closed = True
        self._cancel_active_worker()
        super().done(result)

    def closeEvent(self, event) -> None:
        self._closed = True
        self._cancel_active_worker()
        super().closeEvent(event)
