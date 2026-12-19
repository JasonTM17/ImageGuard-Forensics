"""Tests VirtualCameraSender + nút phát Virtual Camera trong Live Studio."""

from __future__ import annotations

import os
import sys
import types

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


class _FakeCamera:
    def __init__(self, width, height, fps, **_kwargs) -> None:
        self.width, self.height, self.fps = width, height, fps
        self.device = "Fake VCam"
        self.backend = "mock"
        self.sent: list[np.ndarray] = []
        self.closed = False

    def send(self, frame: np.ndarray, *, pace: bool = False) -> None:
        self.sent.append(frame.copy())

    def sleep_until_next_frame(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


def test_sender_letterboxes_and_sends(monkeypatch: pytest.MonkeyPatch) -> None:
    from imageguard.evaluation import virtual_camera as vc

    created: list[_FakeCamera] = []

    def _factory(width, height, fps, **kwargs):
        cam = _FakeCamera(width, height, fps, **kwargs)
        created.append(cam)
        return cam

    fake_module = types.SimpleNamespace(
        PixelFormat=types.SimpleNamespace(BGR=1), Camera=_factory
    )
    monkeypatch.setitem(sys.modules, "pyvirtualcam", fake_module)
    sender = vc.VirtualCameraSender(640, 480, fps=15)
    assert sender.device == "Fake VCam"
    sender.send(np.zeros((240, 320, 3), np.uint8))
    sender.close()
    assert len(created) == 1
    assert created[0].sent[0].shape == (480, 640, 3)
    assert created[0].closed is True


class _FakeReadbackCap:
    def __init__(self, frames, *, opened: bool = True) -> None:
        self._frames = list(frames)
        self._opened = opened
        self._pos = 0
        self.released = False
        self.props: list[tuple[int, float]] = []

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop: int, value: float) -> bool:
        self.props.append((prop, value))
        return True

    def read(self):
        if self._pos >= len(self._frames):
            return False, None
        frame = self._frames[self._pos]
        self._pos += 1
        return True, frame

    def release(self) -> None:
        self.released = True


def test_capture_obs_readback_only_probes_obs_indices_and_matches(monkeypatch) -> None:
    from imageguard.evaluation import virtual_camera as vc

    monkeypatch.setattr(vc.sys, "platform", "win32")
    expected = np.full((72, 128, 3), 100, np.uint8)
    expected[12:42, 20:60] = (20, 200, 240)
    mismatch = np.full_like(expected, 20)
    match = np.clip(expected.astype(np.int16) + 3, 0, 255).astype(np.uint8)
    opened: list[int] = []
    caps: list[_FakeReadbackCap] = []

    def fake_capture(index: int, backend: int):
        opened.append(index)
        if index == 2:
            cap = _FakeReadbackCap([mismatch, match])
        else:
            cap = _FakeReadbackCap([], opened=False)
        caps.append(cap)
        return cap

    monkeypatch.setattr(vc.cv2, "VideoCapture", fake_capture)
    frame, idx, detail = vc.capture_obs_readback(
        expected, start_index=2, skip_index=0, attempts_per_index=3
    )
    assert idx == 2 and frame is not None and detail == ""
    assert opened == [2]  # không mở webcam vật lý index 0/1
    assert caps[0].released is True


def test_capture_obs_readback_rejects_mismatched_device_and_uses_preferred(
    monkeypatch,
) -> None:
    from imageguard.evaluation import virtual_camera as vc

    monkeypatch.setattr(vc.sys, "platform", "win32")
    expected = np.full((72, 128, 3), 90, np.uint8)
    expected[8:36, 16:48] = (240, 80, 30)
    mismatch = np.full_like(expected, 15)

    def fake_capture(index: int, backend: int):
        if index == 3:
            return _FakeReadbackCap([expected])
        return _FakeReadbackCap([mismatch], opened=index == 2)

    monkeypatch.setattr(vc.cv2, "VideoCapture", fake_capture)
    frame, idx, detail = vc.capture_obs_readback(
        expected, start_index=2, preferred_index=3, attempts_per_index=2
    )
    assert idx == 3 and frame is not None and detail == ""

    # Index 2 chỉ trả khung lệch: không được nhận nhầm thiết bị khác.
    frame2, idx2, detail2 = vc.capture_obs_readback(
        expected, start_index=2, max_devices=1, attempts_per_index=2
    )
    assert frame2 is None and idx2 is None
    assert "khong_doc_duoc_obs" in detail2


def test_vcam_check_worker_analyzes_obs_readback_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from imageguard.ui.widgets import live_demo_dialog as live

    expected = np.full((72, 128, 3), 80, np.uint8)
    readback = np.full((72, 128, 3), 120, np.uint8)
    seen: list[tuple[object, str]] = []

    class FakeAnalyzer:
        def analyze(self, frame, *, source_name="frame"):
            seen.append((frame, source_name))
            return SimpleNamespace(verdict=None, outcomes=[])

    monkeypatch.setattr(
        live,
        "capture_obs_readback_frames",
        lambda frame, **kw: ([readback], 2, ""),
    )
    payloads: list[object] = []
    worker = live._VcamCheckWorker(
        expected, object(), FakeAnalyzer(), readback=True, readback_start_index=2
    )
    worker.signals.finished.connect(payloads.append)
    worker.run()
    assert seen[0][0] is readback
    assert seen[0][1] == "obs-virtual-camera-readback"
    payload = payloads[0]
    assert isinstance(payload, tuple) and len(payload) == 4
    assert payload[2] == "obs_readback" and payload[3] == 2

    monkeypatch.setattr(
        live,
        "capture_obs_readback_frames",
        lambda frame, **kw: ([], None, "fail"),
    )
    fallback: list[object] = []
    worker2 = live._VcamCheckWorker(
        expected, object(), FakeAnalyzer(), readback=True, readback_start_index=2
    )
    worker2.signals.finished.connect(fallback.append)
    worker2.run()
    assert np.array_equal(seen[1][0], expected)
    assert not np.array_equal(seen[1][0], readback)
    assert seen[1][1] == "virtual-camera-submitted"
    payload2 = fallback[0]
    assert isinstance(payload2, tuple)
    assert payload2[2] == "submitted" and payload2[3] is None
    assert payload2[0].fallback_from_readback is True
    assert payload2[0].readback_detail == "fail"


def test_run_vcam_self_check_wires_readback_options(qapp, qtbot, monkeypatch, tmp_path) -> None:
    from types import SimpleNamespace

    from imageguard.core.config import load_thresholds
    from imageguard.services.analysis_service import AnalysisService
    from imageguard.ui.widgets import live_demo_dialog as live
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setattr(live, "load_preferred_camera", lambda default=0: 0)
    monkeypatch.setattr(live, "save_preferred_camera", lambda index: None)
    monkeypatch.setattr(live, "friendly_camera_names", lambda: ["Cam A", "Cam B"])
    dlg = LiveDemoStudioDialog(AnalysisService(load_thresholds()), out_dir=tmp_path)
    qtbot.addWidget(dlg)
    calls: list[dict] = []

    class FakeWorker:
        def __init__(self, frame, cfg, analyzer, **kwargs):
            calls.append({"frame": frame, "kwargs": kwargs})
            self.signals = SimpleNamespace(
                finished=SimpleNamespace(connect=lambda *_: None),
                failed=SimpleNamespace(connect=lambda *_: None),
            )

    monkeypatch.setattr(live, "_VcamCheckWorker", FakeWorker)
    started: list[object] = []
    dlg._vcam_pool = SimpleNamespace(
        start=started.append, waitForDone=lambda *_: True
    )
    frame = np.zeros((72, 128, 3), np.uint8)
    dlg.cmb_camera.setCurrentIndex(dlg.cmb_camera.findData(1))
    dlg._last_vcam_frame = frame
    try:
        dlg._vcam = object()
        dlg.chk_virtual_cam.setChecked(True)
        dlg._run_vcam_self_check()
        kwargs = calls[0]["kwargs"]
        assert kwargs["readback"] is True
        assert kwargs["readback_start_index"] == 2
        assert kwargs["readback_skip_index"] == 1
        assert kwargs["preferred_readback_index"] is None
        assert "OBS Virtual Camera" in dlg.lbl_vcam_check.text()
        assert started and started[0].__class__ is FakeWorker

        dlg._vcam_check_worker = None
        dlg._vcam = None
        dlg.chk_virtual_cam.setChecked(False)
        dlg._last_vcam_frame = frame
        dlg._run_vcam_self_check()
        assert calls[1]["kwargs"]["readback"] is False
        assert len(started) == 2
    finally:
        dlg._vcam_check_worker = None
        dlg._vcam = None
        dlg.close()


def test_vcam_check_label_names_obs_source_and_fallback(
    qapp, qtbot, tmp_path
) -> None:
    from types import SimpleNamespace

    from imageguard.core.config import load_thresholds
    from imageguard.core.enums import Verdict
    from imageguard.services.analysis_service import AnalysisService
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    dlg = LiveDemoStudioDialog(AnalysisService(load_thresholds()), out_dir=tmp_path)
    qtbot.addWidget(dlg)
    try:
        result = SimpleNamespace(verdict=Verdict.NO_INDICATION, outcomes=[])
        dlg._on_vcam_check_done((result, None, "obs_readback", 2))
        assert "khung OBS" in dlg.lbl_vcam_check.text()
        assert "trước OBS" not in dlg.lbl_vcam_check.text()
        assert dlg._obs_readback_index == 2
        dlg._on_vcam_check_done((result, None, "submitted", None))
        assert "trước OBS" in dlg.lbl_vcam_check.text()
    finally:
        dlg.close()


def test_capture_obs_readback_frames_collects_unique_frames(
    monkeypatch,
) -> None:
    from imageguard.evaluation import virtual_camera as vc

    monkeypatch.setattr(vc.sys, "platform", "win32")
    expected = np.full((72, 128, 3), 100, np.uint8)
    expected[8:36, 16:48] = (20, 200, 240)
    second = expected.copy()
    second[40:64, 60:110] = (240, 40, 40)
    third = expected.copy()
    third[4:20, 90:124] = (40, 240, 40)
    opened: list[int] = []
    caps: list[_FakeReadbackCap] = []

    def fake_capture(index: int, backend: int):
        opened.append(index)
        cap = _FakeReadbackCap([expected, expected.copy(), second, third])
        caps.append(cap)
        return cap

    monkeypatch.setattr(vc.cv2, "VideoCapture", fake_capture)
    frames, idx, detail = vc.capture_obs_readback_frames(
        expected,
        frames=3,
        start_index=2,
        max_devices=1,
        attempts_per_index=2,
    )
    assert idx == 2 and detail == ""
    assert len(frames) == 3
    assert opened == [2]
    assert caps[0].released is True
    assert np.array_equal(frames[1], second) and np.array_equal(frames[2], third)


def test_capture_obs_readback_rejects_different_scene_with_similar_mean(
    monkeypatch,
) -> None:
    from imageguard.evaluation import virtual_camera as vc

    monkeypatch.setattr(vc.sys, "platform", "win32")
    rng = np.random.default_rng(7)
    expected = np.clip(
        rng.integers(80, 120, (72, 128, 3), dtype=np.int16), 0, 255
    ).astype(np.uint8)
    different = np.clip(
        rng.integers(80, 120, (72, 128, 3), dtype=np.int16), 0, 255
    ).astype(np.uint8)
    assert np.mean(np.abs(expected.astype(np.int16) - different.astype(np.int16))) <= 32
    matched_noisy = np.clip(
        expected.astype(np.int16) + rng.integers(-4, 5, expected.shape), 0, 255
    ).astype(np.uint8)

    def fake_capture_diff(index: int, backend: int):
        return _FakeReadbackCap([different], opened=True)

    monkeypatch.setattr(vc.cv2, "VideoCapture", fake_capture_diff)
    frame, idx, detail = vc.capture_obs_readback(
        expected, start_index=2, max_devices=1, attempts_per_index=2
    )
    assert frame is None and idx is None
    assert "khong_doc_duoc_obs" in detail

    monkeypatch.setattr(
        vc.cv2,
        "VideoCapture",
        lambda index, backend: _FakeReadbackCap([matched_noisy], opened=True),
    )
    frame2, idx2, detail2 = vc.capture_obs_readback(
        expected, start_index=2, max_devices=1, attempts_per_index=2
    )
    assert idx2 == 2 and frame2 is not None and detail2 == ""


def test_vcam_aggregate_multiframe_median_and_effort_primary() -> None:
    from types import SimpleNamespace

    from imageguard.core.enums import Verdict
    from imageguard.evaluation import vcam_self_check as live

    def outcome(spec, verdict, score):
        return SimpleNamespace(spec=spec, verdict=verdict, score=score)

    no_face = SimpleNamespace(
        verdict=Verdict.NOT_APPLICABLE,
        face_count=0,
        sharpness=10.0,
        outcomes=[
            outcome("deepfake_effort", Verdict.NOT_APPLICABLE, None),
            outcome("deepfake_physics", Verdict.NOT_APPLICABLE, None),
        ],
    )
    r1 = SimpleNamespace(
        verdict=Verdict.SUSPICIOUS_INDICATION,
        face_count=1,
        sharpness=100.0,
        outcomes=[
            outcome("deepfake_effort", Verdict.SUSPICIOUS_INDICATION, 0.90),
            outcome("deepfake_physics", Verdict.INCONCLUSIVE, 0.70),
        ],
    )
    r2 = SimpleNamespace(
        verdict=Verdict.SUSPICIOUS_INDICATION,
        face_count=1,
        sharpness=120.0,
        outcomes=[
            outcome("deepfake_effort", Verdict.SUSPICIOUS_INDICATION, 0.98),
            outcome("deepfake_physics", Verdict.INCONCLUSIVE, 0.76),
        ],
    )
    agg = live._vcam_aggregate_results([no_face, r1, r2])
    assert agg.verdict is Verdict.SUSPICIOUS_INDICATION
    assert agg.frames_used == 2 and agg.frames_analyzed == 3
    by_spec = {o.spec: o for o in agg.outcomes}
    assert by_spec["deepfake_effort"].verdict is Verdict.SUSPICIOUS_INDICATION
    assert by_spec["deepfake_effort"].score == pytest.approx(0.94)
    assert by_spec["deepfake_physics"].verdict is Verdict.INCONCLUSIVE
    assert by_spec["deepfake_physics"].score == pytest.approx(0.73)

    # Physics đơn độc suspicious trên 4:2:0 không được nâng verdict khi Effort inconclusive.
    physics_only = live._vcam_aggregate_results(
        [
            SimpleNamespace(
                verdict=Verdict.SUSPICIOUS_INDICATION,
                face_count=1,
                sharpness=50.0,
                outcomes=[
                    outcome("deepfake_effort", Verdict.INCONCLUSIVE, 0.65),
                    outcome("deepfake_physics", Verdict.SUSPICIOUS_INDICATION, 0.91),
                ],
            )
        ]
    )
    assert physics_only.verdict is Verdict.INCONCLUSIVE
    assert any("Physics" in note for note in physics_only.notes)

    # Thiếu model Effort -> fallback Physics + cảnh báo degraded.
    degraded = live._vcam_aggregate_results(
        [
            SimpleNamespace(
                verdict=Verdict.SUSPICIOUS_INDICATION,
                face_count=1,
                sharpness=50.0,
                outcomes=[
                    outcome("deepfake_physics", Verdict.SUSPICIOUS_INDICATION, 0.91),
                ],
            )
        ],
        degraded=("deepfake_effort: missing",),
    )
    assert degraded.verdict is Verdict.SUSPICIOUS_INDICATION
    assert "deepfake_effort: missing" in degraded.degraded
    assert any("thiếu model Effort" in note for note in degraded.notes)

    # Toàn bộ khung không mặt -> NOT_APPLICABLE kèm lý do, không có điểm.
    empty = live._vcam_aggregate_results([no_face, no_face, no_face])
    assert empty.verdict is Verdict.NOT_APPLICABLE
    assert empty.frames_used == 0 and empty.frames_analyzed == 3
    assert "không thấy mặt rõ" in empty.notes
    assert all(o.score is None for o in empty.outcomes)

    # 4 khung hòa phiếu (2 inc 0.56 / 2 no 0.54): median 0.55 <= real_thresh -> NO_INDICATION,
    # verdict Effort phải khớp điểm trung vị thay vì hòa phiếu -> INCONCLUSIVE.
    tie = []
    for verdict, score in (
        (Verdict.INCONCLUSIVE, 0.56),
        (Verdict.INCONCLUSIVE, 0.56),
        (Verdict.NO_INDICATION, 0.54),
        (Verdict.NO_INDICATION, 0.54),
    ):
        tie.append(
            SimpleNamespace(
                verdict=verdict,
                face_count=1,
                sharpness=100.0,
                outcomes=[outcome("deepfake_effort", verdict, score)],
            )
        )
    tie_agg = live._vcam_aggregate_results(tie)
    effort_tie = tie_agg.outcomes[0]
    assert effort_tie.score == pytest.approx(0.55)
    assert effort_tie.verdict is Verdict.NO_INDICATION
    assert tie_agg.verdict is Verdict.NO_INDICATION

    # Điểm từ khung lỗi/không áp dụng không được kéo median; lỗi Effort có ghi chú rõ.
    error_frames = [
        SimpleNamespace(
            verdict=Verdict.ERROR,
            face_count=1,
            sharpness=100.0,
            outcomes=[outcome("deepfake_effort", Verdict.ERROR, 0.99)],
        ),
        SimpleNamespace(
            verdict=Verdict.NOT_APPLICABLE,
            face_count=1,
            sharpness=100.0,
            outcomes=[outcome("deepfake_effort", Verdict.NOT_APPLICABLE, 0.95)],
        ),
        SimpleNamespace(
            verdict=Verdict.NO_INDICATION,
            face_count=1,
            sharpness=100.0,
            outcomes=[
                outcome("deepfake_effort", Verdict.NO_INDICATION, 0.20),
                outcome("deepfake_physics", Verdict.SUSPICIOUS_INDICATION, 0.91),
            ],
        ),
        SimpleNamespace(
            verdict=Verdict.NO_INDICATION,
            face_count=1,
            sharpness=100.0,
            outcomes=[outcome("deepfake_effort", Verdict.NO_INDICATION, 0.30)],
        ),
    ]
    clean = live._vcam_aggregate_results(error_frames)
    assert clean.frames_used == 2
    by_clean = {o.spec: o for o in clean.outcomes}
    assert by_clean["deepfake_effort"].score == pytest.approx(0.25)
    assert by_clean["deepfake_effort"].verdict is Verdict.NO_INDICATION
    assert clean.verdict is Verdict.NO_INDICATION

    all_error = live._vcam_aggregate_results(
        [
            SimpleNamespace(
                verdict=Verdict.ERROR,
                face_count=1,
                sharpness=100.0,
                outcomes=[outcome("deepfake_effort", Verdict.ERROR, None)],
            )
        ]
    )
    assert all_error.verdict is Verdict.ERROR
    assert all_error.frames_used == 0
    assert any("báo lỗi" in note for note in all_error.notes)

    # Physics đơn độc + Effort lỗi: fallback Physics nhưng có cảnh báo Effort lỗi.
    effort_error = live._vcam_aggregate_results(
        [
            SimpleNamespace(
                verdict=Verdict.SUSPICIOUS_INDICATION,
                face_count=1,
                sharpness=100.0,
                outcomes=[
                    outcome("deepfake_effort", Verdict.ERROR, None),
                    outcome("deepfake_physics", Verdict.SUSPICIOUS_INDICATION, 0.91),
                ],
            )
        ]
    )
    assert effort_error.verdict is Verdict.SUSPICIOUS_INDICATION
    assert any("Effort báo lỗi" in note for note in effort_error.notes)


def test_vcam_check_labels_frames_verdicts_and_failure_reset(
    qapp, qtbot, tmp_path
) -> None:
    from imageguard.core.config import load_thresholds
    from imageguard.core.enums import Verdict
    from imageguard.evaluation import vcam_self_check as live
    from imageguard.services.analysis_service import AnalysisService
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    dlg = LiveDemoStudioDialog(AnalysisService(load_thresholds()), out_dir=tmp_path)
    qtbot.addWidget(dlg)
    try:
        agg = live._VcamCheckResult(
            verdict=Verdict.SUSPICIOUS_INDICATION,
            outcomes=[
                live._VcamCheckOutcome(
                    "deepfake_effort", Verdict.SUSPICIOUS_INDICATION, 0.94
                ),
                live._VcamCheckOutcome(
                    "deepfake_physics", Verdict.INCONCLUSIVE, 0.73
                ),
            ],
            frames_used=2,
            frames_analyzed=3,
        )
        dlg._on_vcam_check_done((agg, None, "obs_readback", 2))
        text = dlg.lbl_vcam_check.text()
        assert "Tự kiểm tra (khung OBS · 2/3 khung)" in text
        assert "Effort=0,94 (nghi vấn)" in text
        assert "Physics=0,73 (chưa đủ cơ sở)" in text
        assert "Khung hợp lệ: 2/3" in dlg.lbl_vcam_check.toolTip()
        assert dlg.lbl_vcam_check.styleSheet() != ""
        dlg._on_vcam_check_failed("model lỗi")
        assert dlg.lbl_vcam_check.styleSheet() == ""
        assert "Tự kiểm tra lỗi: model lỗi" in dlg.lbl_vcam_check.text()
        # Dialog đã đóng thì slot không được chạm widget nữa.
        dlg._closed = True
        dlg._on_vcam_check_done((agg, None, "obs_readback", 2))
        assert "Tự kiểm tra lỗi: model lỗi" in dlg.lbl_vcam_check.text()
    finally:
        dlg._closed = False
        dlg.close()


def test_vcam_check_cfg_limits_to_primary_face_without_mutating() -> None:
    from imageguard.core.config import load_thresholds
    from imageguard.evaluation.vcam_self_check import _vcam_check_cfg

    cfg = load_thresholds()
    scoped = _vcam_check_cfg(cfg)
    assert int(scoped.value("deepfake_effort", "max_faces")) == 1
    assert int(scoped.value("deepfake_physics", "max_faces")) == 1
    assert int(cfg.value("deepfake_effort", "max_faces")) == 4
    assert int(cfg.value("deepfake_physics", "max_faces")) == 4


def test_vcam_worker_cancel_stops_before_analyzing() -> None:
    import threading

    from imageguard.ui.widgets import live_demo_dialog as live

    cancel = threading.Event()
    cancel.set()
    called: list[object] = []

    class FakeAnalyzer:
        def analyze(self, frame, **kwargs):
            called.append(frame)
            raise AssertionError("không được chạy khi đã hủy")

    finished: list[object] = []
    worker = live._VcamCheckWorker(
        np.zeros((32, 48, 3), np.uint8),
        object(),
        FakeAnalyzer(),
        readback=False,
        sample_frames=3,
        cancel=cancel,
    )
    worker.signals.finished.connect(finished.append)
    worker.run()
    assert called == [] and finished == []


def test_vcam_check_worker_uses_isolated_runner_and_reports() -> None:
    from imageguard.core.enums import Verdict
    from imageguard.evaluation import vcam_self_check as vsc
    from imageguard.ui.widgets import live_demo_dialog as live

    result = vsc._VcamCheckResult(
        verdict=Verdict.SUSPICIOUS_INDICATION,
        outcomes=[
            vsc._VcamCheckOutcome(
                "deepfake_effort", Verdict.SUSPICIOUS_INDICATION, 0.98
            )
        ],
        frames_used=2,
        frames_analyzed=3,
    )
    calls: dict[str, object] = {}

    def fake_runner(frame, cfg, **kwargs):
        calls["shape"] = frame.shape
        calls["kwargs"] = kwargs
        kwargs["progress"]("Đang đọc lại OBS Virtual Camera…")
        return result, "obs_readback", 2

    worker = live._VcamCheckWorker(
        np.zeros((8, 8, 3), np.uint8),
        object(),
        readback=True,
        sample_frames=3,
        readback_start_index=2,
        runner=fake_runner,
    )
    finished: list[object] = []
    progress: list[str] = []
    worker.signals.finished.connect(finished.append)
    worker.signals.progress.connect(progress.append)
    worker.run()
    assert calls["shape"] == (8, 8, 3)
    kwargs = calls["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["readback"] is True and kwargs["sample_frames"] == 3
    assert progress == ["Đang đọc lại OBS Virtual Camera…"]
    assert len(finished) == 1
    payload = finished[0]
    assert isinstance(payload, tuple)
    assert payload[0] is result and payload[1] is None
    assert payload[2] == "obs_readback" and payload[3] == 2


def test_vcam_check_worker_isolated_cancel_and_error() -> None:
    import threading

    from imageguard.evaluation import vcam_self_check as vsc
    from imageguard.ui.widgets import live_demo_dialog as live

    frame = np.zeros((8, 8, 3), np.uint8)

    def cancel_runner(*_a, **_k):
        raise vsc.VcamCheckCancelled()

    worker = live._VcamCheckWorker(
        frame,
        object(),
        cancel=threading.Event(),
        runner=cancel_runner,
    )
    finished: list[object] = []
    failed: list[str] = []
    worker.signals.finished.connect(finished.append)
    worker.signals.failed.connect(failed.append)
    worker.run()
    assert finished == [] and failed == []

    def error_runner(*_a, **_k):
        raise vsc.VcamCheckError("Quá thời gian kiểm tra model (45s) — hãy thử lại.")

    worker2 = live._VcamCheckWorker(frame, object(), runner=error_runner)
    failed2: list[str] = []
    worker2.signals.failed.connect(failed2.append)
    worker2.run()
    assert len(failed2) == 1 and "Quá thời gian" in failed2[0]


def test_vcam_result_payload_roundtrip_preserves_fields() -> None:
    from imageguard.core.enums import Verdict
    from imageguard.evaluation import vcam_self_check as vsc

    result = vsc._VcamCheckResult(
        verdict=Verdict.SUSPICIOUS_INDICATION,
        outcomes=[
            vsc._VcamCheckOutcome(
                "deepfake_effort", Verdict.SUSPICIOUS_INDICATION, 0.987654
            ),
            vsc._VcamCheckOutcome("deepfake_physics", Verdict.NO_INDICATION, 0.12),
        ],
        frames_used=2,
        frames_analyzed=3,
        notes=["ghi chú"],
        degraded=["deepfake_effort: missing"],
        readback_detail="fail",
        fallback_from_readback=True,
    )
    payload = vsc.result_to_payload(result)
    back = vsc.result_from_payload(payload)
    assert back.verdict is Verdict.SUSPICIOUS_INDICATION
    assert [o.spec for o in back.outcomes] == ["deepfake_effort", "deepfake_physics"]
    assert back.outcomes[0].verdict is Verdict.SUSPICIOUS_INDICATION
    assert back.outcomes[0].score == pytest.approx(0.987654)
    assert back.outcomes[1].verdict is Verdict.NO_INDICATION
    assert back.frames_used == 2 and back.frames_analyzed == 3
    assert back.notes == ["ghi chú"]
    assert back.degraded == ["deepfake_effort: missing"]
    assert back.readback_detail == "fail" and back.fallback_from_readback is True


def test_ort_runtime_thread_override_and_selfcheck_timeout_env(monkeypatch) -> None:
    from imageguard.evaluation import vcam_self_check as vsc
    from imageguard.forensics.ml import ort_runtime

    monkeypatch.setenv("IMAGEGUARD_ORT_INTRA_THREADS", "3")
    assert ort_runtime.intra_op_threads() == 3
    monkeypatch.setenv("IMAGEGUARD_ORT_INTRA_THREADS", "bogus")
    assert 1 <= ort_runtime.intra_op_threads() <= 8
    monkeypatch.setenv("IMAGEGUARD_VCAM_CHECK_TIMEOUT_S", "5")
    assert vsc._vcam_check_timeout_s() == 10.0
    monkeypatch.setenv("IMAGEGUARD_VCAM_CHECK_TIMEOUT_S", "30")
    assert vsc._vcam_check_timeout_s() == 30.0
    monkeypatch.delenv("IMAGEGUARD_VCAM_CHECK_TIMEOUT_S", raising=False)
    assert vsc._vcam_check_timeout_s() == 45.0
    assert vsc._vcam_check_timeout_s(3) == 61.0
    assert vsc._vcam_check_timeout_s(5) == 77.0


def test_run_vcam_self_check_skips_while_model_is_warming(
    qapp, qtbot, monkeypatch, tmp_path
) -> None:
    from imageguard.core.config import load_thresholds
    from imageguard.services.analysis_service import AnalysisService
    from imageguard.ui.widgets import live_demo_dialog as live
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    dlg = LiveDemoStudioDialog(AnalysisService(load_thresholds()), out_dir=tmp_path)
    qtbot.addWidget(dlg)
    monkeypatch.setattr(
        live, "_VcamCheckWorker", lambda *_a, **_k: pytest.fail("không được start")
    )
    try:
        dlg._last_vcam_frame = np.zeros((8, 8, 3), np.uint8)
        dlg._live_preparing_model = True
        dlg._run_vcam_self_check()
        assert "chờ xong" in dlg.lbl_vcam_check.text()
        assert dlg._vcam_check_worker is None
    finally:
        dlg.close()


def test_live_studio_sends_swapped_frame_to_virtual_camera(
    qapp, qtbot, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from imageguard.core.config import load_thresholds
    from imageguard.evaluation import virtual_camera as vc
    from imageguard.services.analysis_service import AnalysisService
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    created: list[_FakeCamera] = []

    def _factory(width, height, fps, **kwargs):
        cam = _FakeCamera(width, height, fps, **kwargs)
        created.append(cam)
        return cam

    monkeypatch.setattr(vc, "VirtualCameraSender", _factory)
    dlg = LiveDemoStudioDialog(AnalysisService(load_thresholds()), out_dir=tmp_path)
    qtbot.addWidget(dlg)
    try:
        dlg.chk_live_swap.setChecked(True)
        dlg.chk_virtual_cam.setChecked(True)
        dlg._live_swap_ready = True
        dlg._send_virtual_camera(np.zeros((480, 640, 3), np.uint8))

        def seen_published_frame() -> bool:
            dlg._poll_virtual_camera()
            return dlg.btn_vcam_check.isEnabled()

        qtbot.waitUntil(seen_published_frame)
        assert created and created[0].sent
        assert "Fake VCam" in dlg.lbl_virtual_cam.text()
        assert dlg.btn_vcam_check.isEnabled()
        dlg._close_virtual_camera()
        assert dlg._vcam is None
        qtbot.waitUntil(lambda: created[0].closed and dlg._retiring_vcam is None)
        assert created[0].closed is True
    finally:
        dlg.close()
