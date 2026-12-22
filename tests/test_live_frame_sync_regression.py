"""Regression tests for exact-mesh 3D scheduling and OBS frozen-hold safety."""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")

from imageguard.evaluation.virtual_camera import PublishedVirtualFrame
from imageguard.ui.widgets.live_demo_dialog import (
    LiveDemoStudioDialog,
    _LiveRenderResult,
)


@pytest.fixture()
def services(tmp_path: Path):
    from imageguard.ui.app import build_services

    return build_services(db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art")


def _setup_neural(dlg) -> None:
    dlg.chk_live_swap.setChecked(True)
    dlg.chk_live_fast.setChecked(True)
    dlg._live_effective_engine = "neural"


def test_yunet_graph_refreshes_only_seeded_target_and_defers_on_same_frame(monkeypatch):
    from threading import Condition, Event, Lock

    from imageguard.evaluation import insight_tracker, live_yunet
    from imageguard.forensics.ml import face_detect
    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v2")
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cuda")
    monkeypatch.setenv("IMAGEGUARD_LIVE_YUNET_CUDA", "1")
    monkeypatch.setenv("IMAGEGUARD_LIVE_YUNET_EVERY", "1")
    monkeypatch.setenv("IMAGEGUARD_LIVE_DETECT_SIDE", "640")
    det = ((480, 160, 320, 320), 0.94, np.ones((5, 2)))
    frames = [np.full((720, 1280, 3), value, np.uint8) for value in (1, 2, 3)]
    calls, results = [], []

    def refresh(frame, foreground):
        calls.append(("refresh", int(frame[0, 0, 0]), foreground))
        return det if frame is frames[1] else None

    def detect(frame, side):
        calls.append(("cpu", int(frame[0, 0, 0]), side))
        return [det]

    def publish(gen, seq, frame, face, mesh, **kwargs):
        results.append((seq, face is det, kwargs["worker_stats"].get("yunet_cuda", False)))
        if seq == len(frames):
            dlg._live_running.clear()
        else:
            dlg._cam_latest_frame = frames[seq]
            dlg._cam_frame_seq += 1

    graph = SimpleNamespace(refresh=refresh, close=lambda: calls.append("close"))
    pose = SimpleNamespace(ready=True, graph_count=3, ensure=lambda: None, close=lambda: None)
    monkeypatch.setattr(live_yunet.StudioYuNet, "open", lambda: graph)
    monkeypatch.setattr(insight_tracker, "StudioPoseTracker", lambda: pose)
    monkeypatch.setattr(face_detect, "detect_faces_details", detect)
    frame_lock = Lock()
    dlg = SimpleNamespace(
        _live_running=Event(), _live_open_gen=1, _live_swap_gen=2, _cam_frame_lock=frame_lock,
        _cam_frame_cond=Condition(frame_lock),
        _cam_latest_frame=frames[0], _cam_frame_seq=1, _cam_lost_through=-1,
        _cam_latest_at=12.25, _det_lock=Lock(), _mesh_prewarm_lock=Lock(),
        _mesh_prewarmed_video=None, _mesh_prewarm_failed=False, _live_mesh_requested=True,
        _publish_live_detection=publish,
    )
    dlg._live_running.set()
    live.LiveDemoStudioDialog._det_worker(dlg, 1)
    assert results == [(1, True, False), (2, True, True), (3, True, False)]
    assert calls == [
        ("cpu", 1, 640), ("refresh", 2, det[0]), ("refresh", 3, det[0]), ("cpu", 3, 640), "close",
    ]


@pytest.mark.parametrize("case", [
    "matched", "onnx_error", "dense_error", "wrong_box", "switch", "stop",
    "provider", "provider_back", "disabled", "partial", "thread_error", "switch_before_mesh",
    "switch_in_combine", "serial_switch_in_combine", "switch_at_publish", "default",
    "deadline_late", "deadline_early", "deadline_expired", "deadline_future",
    "deadline_missing", "deadline_partial", "glasses_cuda", "glasses_serial",
])
def test_parallel_mesh_keeps_one_capture_and_graph_owner(monkeypatch, case):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Condition, Event, Lock, Thread, get_ident

    from imageguard.evaluation import face_3dmm, insight_tracker
    from imageguard.forensics.ml import face_detect
    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v2")
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cuda")
    disabled = case in {"disabled", "serial_switch_in_combine"}
    monkeypatch.setenv("IMAGEGUARD_LIVE_PARALLEL_MESH", "0" if disabled else "1")
    if case in {"default", "glasses_cuda"}:
        monkeypatch.delenv("IMAGEGUARD_LIVE_PARALLEL_MESH")
    if case == "glasses_serial":
        monkeypatch.setenv("IMAGEGUARD_LIVE_PARALLEL_MESH", "0")
    if case.startswith("deadline_"):
        monkeypatch.setenv("IMAGEGUARD_LIVE_PARALLEL_MESH", "deadline")
        # Only the worker sees this clock. The two Event waits use real time.
        age = {
            "deadline_late": 0.095, "deadline_early": 0.085,
            "deadline_expired": 0.181, "deadline_future": -0.01,
            "deadline_missing": 0.100, "deadline_partial": 0.100,
        }[case]
        monkeypatch.setattr(live, "time", SimpleNamespace(perf_counter=lambda: 12.25 + age))
    frame = np.full((120, 200, 3), 90, np.uint8)
    box = (50, 30, 100, 90)
    det = (box, 0.95, np.full((5, 2), 50, np.float32))
    mesh = np.zeros((478, 2), np.float32)
    entered, release, sparse_done, closed = Event(), Event(), Event(), Event()
    calls, reports, failures, owners, combines = [], [], [], [], []

    class Dense:
        observation_3d = object()
        depth = np.ones(478, np.float32)
        view_direction = (0.0, 0.0, 1.0)

        def detect(self, image, *, foreground, timestamp_ms=None):
            calls.append((image is frame, foreground, timestamp_ms, get_ident()))
            entered.set()
            if not release.wait(6):
                failures.append("mesh hung")
            if case == "dense_error":
                raise ValueError("bad mesh")
            found = ((1, 1, 5, 5), *det[1:]) if case == "wrong_box" else det
            return found, mesh

        def close(self):
            closed.set()

    class Sparse:
        ready = True
        graph_count = 2 if case in {"partial", "deadline_partial"} else 3

        def ensure(self):
            owners.append(get_ident())

        def detect_observation(self, image, *, foreground):
            owners.append(get_ident())
            if image is not frame or foreground != box:
                failures.append("wrong observation")
            sparse_done.set()
            if case == "onnx_error":
                raise ValueError("pose unavailable")
            return object()

        def close(self):
            owners.append(get_ident())

    def publish(*args, **kwargs):
        reports.append((args, kwargs))
        if case == "switch_at_publish":
            dlg._live_swap_gen += 1
        LiveDemoStudioDialog._publish_live_detection(dlg, *args, **kwargs)
        dlg._live_running.clear()

    def detect(*_):
        if case == "switch_before_mesh":
            dlg._live_open_gen += 1
        return [det]

    def combine(sparse, dense, landmarks):
        combines.append(landmarks is mesh)
        if case.endswith("switch_in_combine"):
            dlg._live_swap_gen += 1

    tracker = Dense()
    dlg = SimpleNamespace(
        _live_swap_eyes=case.startswith("glasses_"),
        _closed=False, _det_latest=None, _live_det_wakeup_pending=True, _live_metric_pose=None,
        _live_running=Event(), _live_open_gen=2, _live_swap_gen=2, _cam_frame_lock=Lock(),
        _cam_frame_cond=Condition(), _cam_latest_frame=frame, _cam_frame_seq=8, _cam_lost_through=-1,
        _cam_latest_at=12.25, _det_lock=Lock(), _mesh_prewarm_lock=Lock(),
        _mesh_prewarmed_video=tracker, _live_mesh_requested=True,
        _publish_live_detection=publish, _live_cam_failed=SimpleNamespace(emit=lambda *_: failures.append("fatal")),
    )
    monkeypatch.setattr(insight_tracker, "StudioPoseTracker", Sparse)
    monkeypatch.setattr(face_detect, "detect_faces_details", detect)
    monkeypatch.setattr(face_3dmm, "combine_hybrid_observation", combine)
    monkeypatch.setattr(live, "matched_pose", lambda dense, _: dense)
    if case == "thread_error":
        def fail_launch(self):
            raise RuntimeError("cannot start a thread")

        monkeypatch.setattr(ThreadPoolExecutor, "_adjust_thread_count", fail_launch)
    serial = disabled or case in {"partial", "thread_error", "default", "glasses_serial"} or (
        case.startswith("deadline_") and case != "deadline_late"
    )
    if case == "deadline_missing":
        dlg._cam_latest_at = 0.0
    dlg._live_running.set()
    worker = Thread(target=LiveDemoStudioDialog._det_worker, args=(dlg, 2), daemon=True)
    worker.start()
    try:
        if case == "switch_before_mesh":
            release.set()
            worker.join(3)
            assert not worker.is_alive() and not reports and not calls
            assert dlg._mesh_prewarmed_video is tracker and not closed.is_set()
            return
        assert entered.wait(3)
        if not serial:
            assert sparse_done.wait(2), "ONNX did not run while the mesh was blocked"
        assert not reports and not closed.is_set()
        if case == "switch":
            dlg._live_open_gen += 1
            dlg._det_active_seq = 45
            dlg._det_last_yunet_frame_ms = 18.0
        if case == "stop":
            dlg._live_running.clear()
        if case == "provider":
            monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cpu")
        if case == "provider_back":
            # Switching away and back keeps the final provider name unchanged.
            dlg._live_swap_gen += 2
        release.set()
        worker.join(3)
        assert not worker.is_alive() and closed.is_set() and not failures
        assert owners and set(owners) == {worker.ident}
        expected_stamp = None if case == "deadline_missing" else 12250
        assert len(calls) == 1 and calls[0][:3] == (True, box, expected_stamp)
        assert (calls[0][3] == worker.ident) == serial
        if case == "switch":
            assert dlg._det_active_seq == 45 and dlg._det_last_yunet_frame_ms == 18.0
        if case in {"switch", "stop"}:
            assert not reports
            return
        assert len(reports) == 1
        args, info = reports[0]
        assert args[:2] == (2, 8) and args[2] is frame
        assert info["captured_at"] == (0.0 if case == "deadline_missing" else 12.25)
        missing = case in {"wrong_box", "dense_error"}
        assert args[4] is (None if missing else mesh)
        assert combines == ([] if missing or case in {"provider", "provider_back", "onnx_error"} else [True])
        assert info["worker_stats"]["mesh_parallel"] is (not serial)
        if case.endswith("switch_in_combine") or case in {"switch_at_publish", "provider_back"}:
            assert dlg._det_latest is None and dlg._live_metric_pose is None
        else:
            assert dlg._det_latest[1] is frame
    finally:
        dlg._live_running.clear()
        release.set()
        worker.join(3)


def test_parallel_mesh_reset_drops_previously_published_pose(qtbot, services, monkeypatch):
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    frame = np.full((120, 200, 3), 110, np.uint8)
    mesh = np.zeros((478, 2), np.float32)
    old = dlg._live_swap_gen
    dlg._publish_live_detection(
        dlg._live_open_gen, 5, frame, object(), mesh, captured_at=10.0,
        worker_stats={"swap_generation": old}, metric_pose=object(),
    )
    assert dlg._live_metric_pose is not None
    dlg._reset_live_swap()
    assert dlg._det_latest is None and dlg._live_mesh_latest is None
    assert dlg._live_metric_pose is None and not dlg._live_det_wakeup_pending
    dlg._publish_live_detection(
        dlg._live_open_gen, 6, frame, object(), mesh, captured_at=10.04,
        worker_stats={"swap_generation": dlg._live_swap_gen}, metric_pose=object(),
    )
    dlg._publish_live_detection(
        dlg._live_open_gen, 7, frame, object(), mesh, captured_at=10.08,
        worker_stats={"swap_generation": old}, metric_pose=object(),
    )
    assert dlg._det_latest[0] == 6 and dlg._live_mesh_captured_at == 10.04
    dlg.close()


@pytest.fixture()
def delayed_detector(qtbot, services, tmp_path, monkeypatch):
    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setattr(live, "time", SimpleNamespace(perf_counter=lambda: 100.0))
    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v2")
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    _setup_neural(dlg)
    donor = tmp_path / "synthetic.png"
    donor.touch(exist_ok=False)
    monkeypatch.setattr(dlg.cmb_donor, "currentData", lambda: str(donor))
    monkeypatch.setattr(dlg, "_live_compositor", lambda: object())
    monkeypatch.setattr(dlg, "_submit_live_render", lambda *a, **kw: None)
    dlg._live_running.set()
    dlg._live_timer.start(60_000)
    dlg._live_mesh_requested = True
    raw = np.full((32, 40, 3), 123, np.uint8)
    dlg._cam_latest_frame, dlg._cam_frame_seq, dlg._cam_latest_at = raw, 12, 99.99
    mesh = np.zeros((478, 2), np.float32)
    pose = object()
    calls = []
    prepares = []

    def swap(frame, **kw):
        assert kw.get("captured_at") == dlg._live_mesh_captured_at
        calls.append((frame, kw["mesh_landmarks"], kw["metric_pose"]))
        return frame, {}

    def prepare(*args, **kw):
        prepares.append(args[0])
        return SimpleNamespace(swap=swap)

    def publish(seq=12, age=0.01, detected=True, wait_for_model=True):
        det = ((5, 5, 15, 15), 1.0, np.zeros((5, 2), np.float32)) if detected else None
        frame = raw if seq == 12 else raw.copy()
        dlg._publish_live_detection(
            dlg._live_open_gen, seq, frame, det, mesh, captured_at=100.0 - age,
            mesh_view=(0.0, 0.0, 1.0), mesh_depth=np.ones(478, np.float32), metric_pose=pose,
        )
        qtbot.waitUntil(lambda: not dlg._live_det_wakeup_pending)
        if wait_for_model:
            qtbot.waitUntil(lambda: not dlg._live_neural_busy)
        return frame, mesh, pose

    monkeypatch.setattr(dlg, "_get_realtime_swapper", prepare)
    try:
        yield dlg, publish, calls, prepares
    finally:
        dlg._live_render_job = None
        dlg.close()


def test_capture_rates_ignore_rapid_ticks_repeats_and_late_frames():
    from imageguard.ui.widgets.live_demo_dialog import _LiveFrameRates

    rates = _LiveFrameRates()
    rates.sample(100.0, 20)
    for i in range(1, 26):
        if i in (5, 10, 15, 20, 25):
            rates.pasted(19 + i)
            rates.pasted(19 + i)
            rates.pasted(18 + i)
        rates.sample(100 + i / 25 - 0.001, 20 + i)
        rates.sample(100 + i / 25, 20 + i)
    assert rates.capture_fps == 25 and rates.paste_fps == 5
    rates.sample(102.0, 69)
    assert rates.capture_fps == 24 and rates.paste_fps == 0
    rates.sample(102.1, 1)
    assert rates.capture_fps == rates.paste_fps == 0


def test_capture_rates_fast_camera_cannot_slow_down_hand_checks(delayed_detector, monkeypatch):
    from imageguard.ui.widgets import live_demo_dialog as live

    dlg, _, _, _ = delayed_detector
    monkeypatch.delenv("IMAGEGUARD_LIVE_HANDS_EVERY", raising=False)
    monkeypatch.setenv("IMAGEGUARD_LIVE_HANDS_MAX_AGE_MS", "250")
    dlg._live_render_job = object()
    dlg._live_rates.sample(99.0, 12)
    dlg._cam_frame_seq = 42
    dlg._live_render_input_seq = 42
    dlg._on_live_tick()
    assert dlg._live_rates.capture_fps == 30
    dlg._live_hand_frame = 2
    dlg._live_hand_idle_frames = 20
    frame = dlg._cam_latest_frame
    calls = []
    dlg._live_hands = SimpleNamespace(submit=calls.append, close=lambda: None)
    monkeypatch.setattr(dlg._live_render_pool, "start", lambda _: None)
    live.LiveDemoStudioDialog._submit_live_render(
        dlg, object(), frame, object(), None, False, 42, 100.0, waiting_message="",
    )
    assert len(calls) == 1 and calls[0] is frame


def test_delayed_pose_keeps_preview_height_and_reports_two_rates(delayed_detector):
    from PySide6.QtCore import QRect

    dlg, _, _, _ = delayed_detector
    assert dlg.lbl_warning.sizePolicy().retainSizeWhenHidden()
    frame = dlg._cam_latest_frame
    dlg._live_tick_count = 1  # Studio samples telemetry on the first and every fifth tick.
    dlg._present_live_frame(frame, (frame, "", False), 100.0)
    assert "Thu " in dlg.lbl_telemetry.text() and "Ghép mới " in dlg.lbl_telemetry.text()
    layout = dlg.lbl_live.parentWidget().layout()
    heights = []
    for message in ("", "Đang cập nhật khuôn mặt theo khung hình mới…", ""):
        dlg.lbl_warning.setText(message)
        dlg.lbl_warning.setVisible(bool(message))
        layout.invalidate()
        layout.setGeometry(QRect(0, 0, 1325, 800))
        heights.append(dlg.lbl_live.height())
    assert min(heights) > 0 and len(set(heights)) == 1


def test_tracking_notice_ignores_short_holds_even_at_low_fps(delayed_detector, monkeypatch):
    from imageguard.ui.widgets import live_demo_dialog as live

    dlg, _, _, _ = delayed_detector
    frame = dlg._cam_latest_frame
    dlg._live_telemetry_vals = (100.0, 2.0, 100.0, "")
    dlg._live_tick_count = 2
    lag = "Đang cập nhật khuôn mặt theo khung hình mới…"
    turn = "Tạm dừng ghép. Hãy quay mặt về phía camera."
    sent = []
    monkeypatch.setattr(dlg, "_send_virtual_camera", lambda _: sent.append(dlg._live_swap_ready))

    def present(t, msg):
        monkeypatch.setattr(live.time, "perf_counter", lambda: t)
        dlg._present_live_frame(frame, (frame, msg, not msg), t)
        return "" if dlg.lbl_warning.isHidden() else dlg.lbl_warning.text()

    for i in range(48):
        msg = ("", lag, turn, lag)[i % 4]
        assert not present(100 + i * 0.1, msg)
    assert sent == [True, False, False, False] * 12
    assert present(105.5, lag) == lag
    assert "#f1f5f9" in dlg.lbl_warning.styleSheet()
    assert present(105.6, "") == lag
    assert present(105.7, lag) == lag
    assert not present(106.4, "")
    assert not present(107.0, turn)
    assert present(107.8, turn) == turn
    assert "#fef3c7" in dlg.lbl_warning.styleSheet()
    assert present(107.85, lag) == turn
    assert present(107.9, "Mất mô hình") == "Mất mô hình"
    assert not present(108.0, lag)
    dlg._live_model_failure = "Lỗi CUDA"
    assert present(108.1, lag) == "Lỗi CUDA"
    assert "#fee2e2" in dlg.lbl_warning.styleSheet()


def test_tracking_notice_resets_with_session_and_keeps_light_alert(delayed_detector, monkeypatch):
    from imageguard.ui.widgets import live_demo_dialog as live

    dlg, _, _, _ = delayed_detector
    frame = dlg._cam_latest_frame
    dlg._live_tick_count = 2
    dlg._live_telemetry_vals = (15.0, 0.0, 100.0, "Thiếu sáng")
    waiting = frame, "Đang cập nhật khuôn mặt theo khung hình mới…", False
    dlg._present_live_frame(frame, waiting, 100.0)
    assert dlg.lbl_warning.text() == "Thiếu sáng"
    dlg._reset_live_swap()
    monkeypatch.setattr(live.time, "perf_counter", lambda: 102.0)
    dlg._present_live_frame(frame, waiting, 102.0)
    assert dlg.lbl_warning.text() == "Thiếu sáng"


@pytest.mark.parametrize("hint", [
    "Tạm dừng ghép. Hãy để camera thấy rõ khuôn mặt.",
    "Tạm dừng ghép khi quay nghiêng quá xa.",
    "Hãy nhìn thẳng hơn và giữ mặt đủ sáng để gắn mặt ổn định.",
])
def test_face_hints_require_sustained_loss_but_output_stops_immediately(
    delayed_detector, monkeypatch, hint,
):
    from imageguard.ui.widgets import live_demo_dialog as live

    dlg, _, _, _ = delayed_detector
    frame = dlg._cam_latest_frame
    dlg._live_tick_count = 2
    sent = []
    monkeypatch.setattr(dlg, "_send_virtual_camera", lambda _: sent.append(dlg._live_swap_ready))

    def show(now, message):
        monkeypatch.setattr(live.time, "perf_counter", lambda: now)
        dlg._present_live_frame(frame, (frame, message, not message), now)
        return dlg.lbl_warning.text()

    for i in range(10):
        assert show(100.0 + i * 0.2, hint) == ""
        assert show(100.1 + i * 0.2, "") == ""
    assert sent == [False, True] * 10
    assert show(102.0, hint) == ""
    assert show(102.8, hint) == hint
    assert "#fef3c7" in dlg.lbl_warning.styleSheet()
    dlg._live_model_failure = "Lỗi CUDA"
    assert show(102.9, hint) == "Lỗi CUDA"
    assert "#fee2e2" in dlg.lbl_warning.styleSheet()


def test_missing_target_skips_idle_job_then_dispatches_same_capture(delayed_detector):
    dlg, publish, calls, _ = delayed_detector
    frame = dlg._cam_latest_frame
    dlg._det_latest = (11, frame.copy(), None)
    dlg._on_live_tick()
    assert not dlg._live_preparing_model
    assert dlg._live_neural_thread is None
    assert dlg._live_render_input_seq == 12
    publish(12)
    assert len(calls) == 1 and calls[0][0] is frame


def test_no_detection_at_start_does_not_leave_model_preparing(delayed_detector, qtbot):
    dlg, _, calls, _ = delayed_detector
    dlg._on_live_tick()
    qtbot.waitUntil(lambda: not dlg._live_neural_busy)
    assert not calls and not dlg._live_preparing_model


def test_worker_reuse_idle_then_stop_without_leaving_pending_work(delayed_detector, monkeypatch):
    from imageguard.ui.widgets import live_demo_dialog as live

    dlg, publish, calls, _ = delayed_detector
    monkeypatch.setattr(live, "_LIVE_WORKER_IDLE_S", 5.0)
    publish(11)
    first = dlg._live_neural_thread
    assert first is not None and not dlg._live_neural_busy
    publish(12)
    assert len(calls) == 2 and dlg._live_neural_thread is first
    assert not dlg._live_neural_busy and dlg._live_neural_pending is None
    dlg.stop_live_preview()
    first.join(timeout=1.0)
    assert not first.is_alive() and dlg._live_neural_pending is None


def test_worker_reuse_restarts_after_idle_timeout(delayed_detector, monkeypatch):
    from imageguard.ui.widgets import live_demo_dialog as live

    dlg, publish, calls, _ = delayed_detector
    monkeypatch.setattr(live, "_LIVE_WORKER_IDLE_S", 0.0)
    publish(11)
    first = dlg._live_neural_thread
    if first is not None:
        first.join(timeout=1.0)
        assert not first.is_alive()
    publish(12)
    assert len(calls) == 2 and not dlg._live_neural_busy


def test_worker_reuse_fences_generation_and_model_failure(delayed_detector, monkeypatch, qtbot):
    from imageguard.ui.widgets import live_demo_dialog as live

    dlg, publish, calls, _ = delayed_detector
    monkeypatch.setattr(live, "_LIVE_WORKER_IDLE_S", 5.0)
    publish(11)
    worker = dlg._live_neural_thread
    dlg._reset_live_swap()
    worker.join(timeout=1.0)
    assert not worker.is_alive() and dlg._live_neural_result is None
    _setup_neural(dlg)

    def failed(*args, **kwargs):
        raise live.LiveModelProcessError("CUDA unavailable")

    monkeypatch.setattr(dlg, "_get_realtime_swapper", failed)
    publish(12)
    qtbot.waitUntil(lambda: dlg._live_neural_thread is None)
    assert len(calls) == 1 and dlg._live_model_failure
    assert dlg._live_neural_result is None and not dlg._live_swap_fresh
    dlg._schedule_live_neural_swap(Path(dlg.cmb_donor.currentData()))
    assert dlg._live_neural_pending is None and dlg._live_neural_thread is None


def test_fresh_observation_dispatches_before_pending_camera_tick(delayed_detector, monkeypatch):
    dlg, publish, calls, _ = delayed_detector
    dlg._live_render_input_seq = 11
    # The camera reader advanced first. Its Qt tick is waiting behind a render.
    monkeypatch.setattr(dlg, "_on_live_tick", lambda **kw: None)
    frame, mesh, pose = publish(11, age=0.15)
    assert len(calls) == 1
    assert all(a is b for a, b in zip(calls[0], (frame, mesh, pose), strict=True))
    assert dlg._sync_target_seq == 11 and dlg._live_render_input_seq == 12


def test_capture_rates_wrapping_fit_details_do_not_resize_camera(delayed_detector):
    from PySide6.QtCore import QRect

    dlg, _, _, _ = delayed_detector
    panel = dlg.lbl_live.parentWidget().layout()
    short = "Thiết bị [1] · 1280×720 · Thu 25.0 FPS · Ghép mới 10.0 FPS · 3D v2"
    full = short + " · Luma 102.4/255 · Độ nét Laplacian 103 · Swap EP CUDA · 3DMM Fit · gap=3 khung"
    heights = []
    for text in (short, full, short):
        dlg.lbl_telemetry.setText(text)
        panel.invalidate()
        panel.setGeometry(QRect(0, 0, 720, 800))
        heights.append(dlg.lbl_live.height())
    assert min(heights) > 0 and len(set(heights)) == 1


@pytest.mark.parametrize("busy,seq", [(False, 12), (True, 12), (True, 11)])
def test_late_mesh_dispatch_without_another_capture(delayed_detector, qtbot, busy, seq):
    dlg, publish, calls, prepares = delayed_detector
    if busy:
        dlg._live_render_job = object()
    dlg._on_live_tick()
    qtbot.waitUntil(lambda: not dlg._live_neural_busy)
    assert dlg._live_render_input_seq == 12 and not calls

    age = 0.05 if seq == 11 else 0.01
    expected = publish(seq, age=age)
    assert len(calls) == 1
    assert all(got is want for got, want in zip(calls[0], expected, strict=True))
    assert dlg._live_neural_meta["source_seq"] == seq
    assert dlg._live_neural_meta["source_captured_at"] == pytest.approx(100.0 - age)
    # A fast model completion also wakes this slot, without a new detection.
    dlg._on_live_det_ready(dlg._live_open_gen)
    qtbot.waitUntil(lambda: not dlg._live_neural_busy)
    assert len(calls) == len(prepares) == 1


@pytest.mark.parametrize("camera_advanced", [False, True])
@pytest.mark.parametrize("case", ["expired", "future", "lag", "lost", "minimized", "hand", "stopped"])
def test_late_mesh_dispatch_respects_guards(delayed_detector, qtbot, monkeypatch, case, camera_advanced):
    dlg, publish, calls, prepares = delayed_detector
    dlg._live_render_job = object()
    dlg._on_live_tick()
    qtbot.waitUntil(lambda: not dlg._live_neural_busy)
    if camera_advanced:
        dlg._live_render_input_seq = 11
        monkeypatch.setattr(dlg, "_on_live_tick", lambda **kw: None)
    if case == "minimized":
        monkeypatch.setattr(dlg, "isMinimized", lambda: True)
    elif case == "hand":
        dlg._live_hand_blocks_model = True
        dlg._live_neural_result = dlg._cam_latest_frame.copy()
        dlg._live_neural_meta = {"inference_finished_at": 99.99}
    elif case == "stopped":
        dlg._live_timer.stop()
    publish(
        seq={"lag": 6, "future": 13}.get(case, 12),
        age=0.25 if case == "expired" else 0.01, detected=case != "lost",
    )
    assert not calls and not prepares


def test_duplicate_observation_skips_preparation(delayed_detector, qtbot):
    dlg, publish, calls, prepares = delayed_detector
    dlg._live_render_job = object()
    publish()
    assert len(calls) == len(prepares) == 1
    dlg._cam_frame_seq += 1
    dlg._cam_latest_frame = dlg._cam_latest_frame.copy()
    dlg._on_live_tick()
    qtbot.waitUntil(lambda: not dlg._live_neural_busy)
    assert len(calls) == len(prepares) == 1


@pytest.mark.parametrize("case", ["fresh", "expired", "hand", "hand_timeout"])
def test_queued_observation_during_preparation(delayed_detector, monkeypatch, qtbot, case):
    from threading import Event

    from imageguard.ui.widgets import live_demo_dialog as live

    dlg, publish, calls, prepares = delayed_detector
    dlg._live_render_job = object()
    monkeypatch.setenv("IMAGEGUARD_LIVE_HAND_PAUSE_MAX_S", "0.8")
    entered, release = Event(), Event()
    prepare = dlg._get_realtime_swapper

    def slow_prepare(*args, **kwargs):
        entered.set()
        if not release.wait(5):
            raise RuntimeError("preparation timed out")
        return prepare(*args, **kwargs)

    monkeypatch.setattr(dlg, "_get_realtime_swapper", slow_prepare)
    try:
        publish(seq=11, wait_for_model=False)
        assert entered.wait(2)
        if case.startswith("hand"):
            clean = dlg._cam_latest_frame.copy()
            dlg._live_hand_blocks_model = True
            dlg._live_neural_result = clean
            dlg._live_neural_meta = {"inference_finished_at": 99.99}
            if case == "hand_timeout":
                dlg._live_comp_texture = dlg._live_swap_gen, 10, 99.0
        expected = publish(seq=12, wait_for_model=False)
        if case == "expired":
            monkeypatch.setattr(live.time, "perf_counter", lambda: 100.25)
    finally:
        release.set()
    qtbot.waitUntil(lambda: not dlg._live_neural_busy)
    assert len(calls) == int(case in {"fresh", "hand_timeout"})
    if case == "hand":
        assert dlg._live_neural_result is clean and dlg._live_neural_last_input is None
    if calls:
        assert all(got is want for got, want in zip(calls[0], expected, strict=True))
    assert len(prepares) == 1
    assert not dlg._live_preparing_model


@pytest.mark.parametrize("metric", [False, True])
@pytest.mark.parametrize(
    "pasted,reset,exact_seq,expected",
    [(True, False, 8, []), (True, False, 10, [10]), (False, False, 8, [8]), (True, True, 8, [8])],
)
def test_pasted_sequence_blocks_rewind_but_allows_recovery(
    qtbot, services, monkeypatch, metric, pasted, reset, exact_seq, expected,
):
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        _setup_neural(dlg)
        latest = np.full((32, 40, 3), 140, np.uint8)
        observed = latest if exact_seq == 10 else np.full_like(latest, 100)
        # Drive the actual worker synchronously. The camera has moved ahead
        # while the detector is still processing an earlier capture.
        jobs = []
        monkeypatch.setattr(dlg._live_render_pool, "start", jobs.append)
        monkeypatch.setattr(dlg, "_maybe_kick_next_live_tick", lambda: None)
        monkeypatch.setattr(dlg, "_send_virtual_camera", lambda *_a, **_kw: None)
        monkeypatch.setattr(dlg, "_live_preview_throttled", lambda: True)
        decision = {"compositor_state": "pasted" if pasted else "held"}
        monkeypatch.setattr(dlg, "_compose_live_frame", lambda *_: ((latest, "", pasted), decision))
        dlg._live_processed_seq = 10
        dlg._submit_live_render(object(), latest, None, None, False, 10, time.perf_counter(), waiting_message="")
        worker = jobs.pop()
        result = worker._task(worker._emit_progress, worker.cancelled)
        dlg._on_live_render_done("live-render", result, "")
        if reset:
            dlg._reset_live_swap()
            _setup_neural(dlg)

        dlg._live_running.set()
        dlg._live_timer.start(60_000)
        now = time.perf_counter()
        dlg._cam_latest_frame, dlg._cam_frame_seq, dlg._cam_latest_at = latest, 10, now
        dlg._live_neural_result = observed
        dlg._live_metric_pose = object() if metric else None
        dlg._det_latest = (exact_seq, observed, ((5, 5, 15, 15), 1.0, np.zeros((5, 2), np.float32)))
        dlg._live_mesh_latest = (exact_seq, observed, np.zeros((478, 2), np.float32))
        dlg._live_mesh_captured_at = now - 0.08
        submitted = []
        monkeypatch.setattr(dlg, "_prepare_live_compositor", lambda *_: (object(), ""))
        monkeypatch.setattr(dlg, "_submit_live_render", lambda *a, **kw: submitted.append(a[5]))
        dlg._on_live_tick()
        assert submitted == expected
    finally:
        dlg.close()


@pytest.mark.parametrize("metric", [True, False])
@pytest.mark.parametrize("pasted", [True, False])
def test_render_cadence_late_refinement_with_new_capture(qtbot, services, monkeypatch, metric, pasted):
    """A refinement can rescue a held capture but must not displace a newer one after success."""
    from imageguard.evaluation import tracker_compositor as tracker
    from imageguard.ui.widgets import live_demo_dialog as live

    clock = [100.0]
    monkeypatch.setattr(live, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        _setup_neural(dlg)
        dlg._live_running.set()
        dlg._live_timer.start(60_000)
        first = np.full((32, 40, 3), 10, np.uint8)
        next_frame = np.full_like(first, 11)
        mesh = np.zeros((478, 2), np.float32)
        det = ((5, 5, 15, 15), 1.0, np.zeros((5, 2), np.float32))
        dlg._live_neural_result = first
        dlg._live_processed_seq = 10
        dlg._live_rendered_det_seq = 9
        dlg._last_pasted_seq = 10 if pasted else 9
        dlg._live_metric_pose = object() if metric else None
        dlg._det_latest = (10, first, det)
        dlg._live_mesh_latest = (10, first, mesh)
        dlg._live_mesh_captured_at = 99.95
        dlg._cam_latest_frame, dlg._cam_frame_seq, dlg._cam_latest_at = next_frame, 11, 99.985
        submitted = []
        monkeypatch.setattr(dlg, "_prepare_live_compositor", lambda *_: (object(), ""))
        monkeypatch.setattr(dlg, "_submit_live_render", lambda *a, **kw: submitted.append(a[4:6]))
        monkeypatch.setattr(
            tracker, "correct_stale_pose_transform", lambda *_: (det[2], np.eye(2, 3, dtype=np.float32)),
        )
        dlg._maybe_kick_next_live_tick()
        assert submitted == ([] if pasted else [(True, 10)])
        # The next exact capture arrives before the ordinary, bounded wait expires.
        clock[0] += 0.010
        dlg._det_latest = (11, next_frame, det)
        dlg._live_mesh_latest = (11, next_frame, mesh)
        dlg._live_mesh_captured_at = 99.985
        dlg._maybe_kick_next_live_tick()
        assert submitted == ([(True, 11)] if pasted else [(True, 10), (True, 11)])
        assert dlg._live_rendered_det_seq == 11
    finally:
        dlg.close()


@pytest.mark.parametrize("outcome", ["published", "timeout", "no_budget", "consumed", "expired"])
def test_render_cadence_keeps_only_remaining_mesh_wait(qtbot, services, monkeypatch, outcome):
    from imageguard.evaluation import tracker_compositor as tracker
    from imageguard.ui.widgets import live_demo_dialog as live

    clock = [100.0]
    monkeypatch.setattr(live, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        _setup_neural(dlg)
        dlg._live_running.set()
        dlg._live_timer.start(60_000)
        raw = np.zeros((32, 40, 3), np.uint8)
        mesh = np.zeros((478, 2), np.float32)
        det = ((5, 5, 15, 15), 1.0, np.zeros((5, 2), np.float32))
        dlg._live_neural_result = raw
        dlg._live_processed_seq = dlg._live_rendered_det_seq = 8
        dlg._live_metric_pose = object()
        dlg._det_latest = (8, raw, det)
        dlg._live_mesh_latest = (8, raw, mesh)
        dlg._live_mesh_captured_at = 99.87
        dlg._det_active_seq, dlg._det_active_started = 10, 99.955
        dlg._det_last_track_frame_ms = 70.0
        dlg._live_last_submit_at = 99.94
        dlg._cam_latest_frame, dlg._cam_frame_seq, dlg._cam_latest_at = raw, 11, 99.978
        submitted = []
        monkeypatch.setattr(dlg, "_prepare_live_compositor", lambda *_: (object(), ""))
        monkeypatch.setattr(dlg, "_submit_live_render", lambda *a, **kw: submitted.append(a[4:6]))
        monkeypatch.setattr(
            tracker, "correct_stale_pose_transform", lambda *_: (det[2], np.eye(2, 3, dtype=np.float32)),
        )
        if outcome != "no_budget":
            dlg._on_live_tick()
            assert not submitted
            assert clock[0] < dlg._live_mesh_wait_until <= clock[0] + live._LIVE_MESH_WAIT_CAP_S
        deadline = dlg._live_mesh_wait_until
        clock[0] += 0.012
        dlg._cam_frame_seq, dlg._cam_latest_at = 12, clock[0]
        if outcome == "consumed":
            dlg._live_processed_seq = 10
        elif outcome == "expired":
            dlg._det_active_started = clock[0] - 0.19
        dlg._on_live_tick()
        if outcome in {"no_budget", "consumed", "expired"}:
            assert submitted == [(False, 12)]
            return
        assert not submitted and dlg._live_mesh_wait_until == deadline
        if outcome == "published":
            clock[0] += 0.013
            dlg._det_latest = (10, raw, det)
            dlg._live_mesh_latest = (10, raw, mesh)
            dlg._live_mesh_captured_at = 99.945
        else:
            clock[0] = deadline + 0.001
        dlg._on_live_tick()
        assert submitted == ([(True, 10)] if outcome == "published" else [(False, 12)])
    finally:
        dlg.close()


@pytest.mark.parametrize("metric", [False, True])
def test_exact_mesh_is_rendered_after_stale_camera_watermark(qtbot, services, monkeypatch, metric):
    import time

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        _setup_neural(dlg)
        dlg._live_running.set()
        dlg._live_timer.start(60_000)
        latest = np.full((32, 40, 3), 140, np.uint8)
        observed = np.full_like(latest, 100)
        det = ((5, 5, 15, 15), 1.0, np.zeros((5, 2), np.float32))
        mesh = np.zeros((478, 2), np.float32)
        depth = np.ones(478, np.float32)
        view = (0.0, 0.0, 1.0)
        now = time.perf_counter()
        dlg._live_neural_result = observed
        dlg._live_metric_pose = object() if metric else None
        dlg._det_latest = (8, observed, det)
        dlg._live_mesh_latest = (8, observed, mesh)
        dlg._live_mesh_captured_at = now - 0.08
        dlg._live_mesh_view = view
        dlg._live_mesh_depth = depth
        # A stale latest frame C=10 was already rendered before this detector obs.
        dlg._live_processed_seq = 10
        dlg._live_rendered_det_seq = -1
        dlg._live_mesh_wait_until = 0.0
        dlg._live_last_submit_at = 0.0
        dlg._cam_latest_frame, dlg._cam_frame_seq, dlg._cam_latest_at = latest, 10, now
        submitted = []
        monkeypatch.setattr(dlg, "_prepare_live_compositor", lambda *_: (object(), ""))
        monkeypatch.setattr(
            dlg,
            "_submit_live_render",
            lambda comp, frame, det_, mesh_, exact, seq, *_a, **kw: submitted.append(
                (comp, frame, det_, mesh_, exact, seq, kw)
            ),
        )
        dlg._on_live_tick()
        assert len(submitted) == 1
        _comp, frame, _det, mesh_, exact, seq, kw = submitted[0]
        assert frame is observed and seq == 8 and exact is True
        assert mesh_ is mesh and kw["mesh_view"] == view and kw["mesh_depth"] is depth
        assert dlg._live_rendered_det_seq == 8
        # Watermark never moves backwards even though the exact frame is older.
        assert dlg._live_processed_seq == 10
        dlg._on_live_tick()
        assert len(submitted) == 1
    finally:
        dlg.close()


@pytest.mark.parametrize("ready", [True, False])
def test_fast_metric_wait_is_bounded_and_does_not_consume_frame(qtbot, services, monkeypatch, ready):
    from imageguard.ui.widgets import live_demo_dialog as live

    clock = [10.0]
    monkeypatch.setattr(live, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        _setup_neural(dlg)
        dlg._live_running.set()
        dlg._live_timer.start(60_000)
        frame = np.zeros((32, 40, 3), np.uint8)
        mesh = np.zeros((478, 2), np.float32)
        det = ((5, 5, 15, 15), 1.0, np.zeros((5, 2), np.float32))
        dlg._live_neural_result = frame.copy()
        dlg._live_neural_meta = {"source_seq": 9, "model_round_trip_ewma_ms": 20.0}
        dlg._live_metric_pose = object()
        dlg._det_latest = (10, frame, det)
        dlg._live_mesh_latest = (10, frame, mesh)
        dlg._live_mesh_captured_at = clock[0] - 0.010
        dlg._cam_latest_frame, dlg._cam_frame_seq, dlg._cam_latest_at = frame, 10, clock[0]
        submitted, scheduled = [], []
        monkeypatch.setattr(dlg, "_prepare_live_compositor", lambda *a: scheduled.append(a[0]) or (object(), ""))
        monkeypatch.setattr(dlg, "_submit_live_render",
                            lambda c, f, d, m, exact, seq, *a, **kw: submitted.append((seq, exact)))
        dlg._on_live_tick()
        assert not submitted and scheduled == [10]
        assert dlg._live_rendered_det_seq < 10
        clock[0] += 0.012
        if ready:
            dlg._live_neural_meta["source_seq"] = 10
        dlg._on_live_tick()
        if not ready:
            assert not submitted
            clock[0] += 0.011
            dlg._on_live_tick()
        dlg._on_live_tick()
        assert submitted == [(10, True)]
        assert not dlg._sync_timer.isActive()
        # A slow worker must not be granted another wait.
        clock[0] += 0.033
        dlg._live_neural_meta["model_round_trip_ewma_ms"] = 22.1
        dlg._cam_frame_seq = 11
        dlg._cam_latest_at = dlg._live_mesh_captured_at = clock[0]
        dlg._det_latest, dlg._live_mesh_latest = (11, frame, det), (11, frame, mesh)
        dlg._on_live_tick()
        assert submitted[-1] == (11, True)
    finally:
        dlg.close()


def test_matching_capture_can_skip_motion_but_not_fit_or_next_frame(qtbot, services, tmp_path, monkeypatch):
    from imageguard.evaluation.face_mesh import mesh_anchors
    from imageguard.evaluation.tracker_compositor import (
        FaceTrackerCompositor,
        live_motion_reference,
    )
    from imageguard.ui.widgets import live_demo_dialog as live

    clock = [100.0]
    monkeypatch.setattr(live, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    _setup_neural(dlg)
    dlg._live_running.set()
    dlg._live_mesh_requested = True
    comp = FaceTrackerCompositor(fade_seconds=0.0, coherent_3d_mode=True)
    raw = np.zeros((256, 256, 3), np.uint8)
    face = np.full_like(raw, 130)
    mesh = np.random.default_rng(102).uniform(45, 211, size=(478, 2)).astype(np.float32)
    mesh[[33, 133, 362, 263, 1, 61, 291]] = (
        (75, 90), (105, 90), (151, 90), (181, 90), (128, 124), (106, 164), (150, 164),
    )
    depth = np.linspace(-5, 5, len(mesh), dtype=np.float32)
    view = (0.0, 0.0, 1.0)
    det = ((44, 44, 168, 168), 1.0, mesh_anchors(mesh))
    source = tmp_path / "synthetic.png"
    with source.open("xb") as file:
        file.write(b"synthetic")
    calls = []
    maps = comp._live_motion_maps

    def motion(*args):
        calls.append(True)
        return maps(*args)

    def swap(frame, **kwargs):
        clock[0] += 0.016
        assert kwargs["metric_pose"] is dlg._live_metric_pose
        return frame, {
            "alignment_method": "3d_metric",
            "landmarks": det[2].tolist(), "crop_mat": np.eye(2, 3, dtype=np.float32),
            "face_crop": face, "crop_mask": np.ones((256, 256), np.float32),
            "generated_mesh": mesh, "crop_fit_offsets": np.zeros((256, 256, 2), np.float32),
            "motion_ref": live_motion_reference(frame),
        }

    def submit(seq, frame):
        dlg._cam_frame_seq = seq
        dlg._det_latest = (seq, frame, det)
        dlg._live_mesh_latest = (seq, frame, mesh)
        dlg._live_mesh_depth = depth
        dlg._live_mesh_view = view
        dlg._live_metric_pose = object()
        dlg._schedule_live_neural_swap(source)
        qtbot.waitUntil(lambda: not dlg._live_neural_busy, timeout=3000)

    def show(seq, frame):
        return dlg._compose_live_frame(comp, dlg._live_swap_gen, frame, det, mesh, True, seq, view, depth)

    monkeypatch.setattr(comp, "_live_motion_maps", motion)
    monkeypatch.setattr(dlg, "_get_realtime_swapper", lambda *a, **kw: SimpleNamespace(swap=swap))
    try:
        submit(10, raw)
        result, info = show(10, raw)
        assert result[2] and info["fit_3d"] and info["frame_sync_direct"]
        assert info["model_round_trip_ewma_ms"] == 16.0 and info["seq_gap"] == 0
        assert not calls and not info["motion_correction"]
        assert np.any(result[0]) and not np.any(raw)
        next_result, info = show(11, raw.copy())
        assert next_result[2] and info["seq_gap"] == 1 and len(calls) == 1
        assert not info.get("frame_sync_direct")
        np.testing.assert_allclose(result[0], next_result[0], atol=1)
        other = raw.copy()
        submit(12, other)
        _, info = show(12, raw)
        assert not info.get("frame_sync_direct") and len(calls) == 2
        dlg._reset_live_swap()
        assert dlg._live_neural_source_ref is None
    finally:
        dlg.close()


@pytest.fixture
def crop_gap(qtbot, services, monkeypatch):
    from imageguard.evaluation.face_mesh import mesh_anchors
    from imageguard.evaluation.tracker_compositor import (
        FaceTrackerCompositor,
        live_motion_reference,
    )
    from imageguard.ui.widgets import live_demo_dialog as live

    clock = [100.0]
    monkeypatch.setattr(live, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setenv("IMAGEGUARD_LIVE_PROFILE_GUARD", "1")
    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v2")
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    _setup_neural(dlg)
    dlg._live_mesh_requested = True
    comp = FaceTrackerCompositor(fade_seconds=0.0, coherent_3d_mode=True)
    frame = np.zeros((256, 256, 3), np.uint8)
    mesh = np.random.default_rng(102).uniform(45, 211, size=(478, 2)).astype(np.float32)
    mesh[[33, 133, 362, 263, 1, 61, 291]] = (
        (75, 90), (105, 90), (151, 90), (181, 90), (128, 124), (106, 164), (150, 164),
    )
    depth = np.linspace(-5, 5, len(mesh), dtype=np.float32)
    view = (0.0, 0.0, 1.0)
    det = ((44, 44, 168, 168), 1.0, mesh_anchors(mesh))

    def render(seq, *, submit=True, tracked=True, hand=False, **changes):
        if submit:
            face = np.full_like(frame, 90 if changes else 170)
            dlg._live_neural_result = face
            dlg._live_neural_prev_pts = det[2]
            dlg._live_neural_meta = {
                "source_seq": seq, "inference_finished_at": clock[0],
                "face_crop": face, "crop_mask": np.ones(frame.shape[:2], np.float32),
                "crop_mat": np.eye(2, 3, dtype=np.float32), "motion_ref": live_motion_reference(frame),
                "mesh_landmarks": mesh, "mesh_view": view, "mesh_depth": depth,
                "generated_mesh": mesh, "crop_fit_offsets": np.zeros((*frame.shape[:2], 2), np.float32),
                "alignment_method": "3d_metric", **changes,
            }
            dlg._live_swap_fresh = True
        return dlg._compose_live_frame(
            comp, dlg._live_swap_gen, frame, det, mesh if tracked else None, tracked, seq,
            view if tracked else None, depth if tracked else None, hand_covering_face=hand,
        )

    try:
        yield dlg, clock, render
    finally:
        comp.reset()
        dlg.close()


def test_texture_clock_uses_source_capture_even_after_rejection_or_future_reply(crop_gap):
    dlg, clock, render = crop_gap
    first, info = render(10, source_captured_at=99.83)
    assert first[2] and info["texture_age_ms"] == 170.0
    clock[0] += 0.03
    held, info = render(11, source_captured_at=100.02, generated_mesh=None)
    assert held[2] and info["texture_age_ms"] == 200.0
    clock[0] += 0.02
    held, info = render(12, source_seq=15, source_captured_at=100.03)
    assert held[2] and info["seq_gap"] == 2 and info["texture_age_ms"] == 220.0
    assert dlg._live_swap_fresh
    replaced, info = render(15, submit=False)
    assert replaced[2] and info["texture_age_ms"] == 20.0


def test_delayed_pose_does_not_blame_frontal_user_for_expired_input(crop_gap):
    _, clock, render = crop_gap
    output, decision = render(10, source_captured_at=clock[0] - 1.01)
    assert not output[2] and decision["reason"] == "stale_profile"
    assert "quay mặt" not in output[1] and "cập nhật" in output[1]


def test_texture_clock_rejects_expired_capture_despite_recent_completion(crop_gap):
    dlg, clock, render = crop_gap
    output, decision = render(10, hand=True, source_captured_at=clock[0] - 1.01)
    assert not output[2] and decision["reason"] == "stale_profile"
    assert decision["texture_age_ms"] == 1010.0
    assert render(11, source_captured_at=clock[0] - 0.02)[0][2]
    assert dlg._profile_hold is None


def test_texture_clock_frozen_frame_cannot_borrow_new_crop_timestamp(crop_gap, monkeypatch):
    dlg, clock, render = crop_gap
    output, decision = render(10, source_captured_at=99.15)
    assert output[2]
    gen = dlg._live_swap_gen
    raw = np.zeros_like(output[0])
    dlg._live_running.set()
    dlg._live_render_job = (object(), gen, raw, clock[0])
    monkeypatch.setattr(dlg, "_send_virtual_camera", lambda *_a, **_kw: None)
    monkeypatch.setattr(dlg, "_live_preview_throttled", lambda: True)
    clock[0] += 0.02
    result = _LiveRenderResult(raw, output, decision, 100.0, 20.0, frame_seq=10)
    dlg._on_live_render_done("live-render", result, "")
    assert decision["texture_age_ms"] == 870.0
    assert dlg._frozen_live_frame(gen, 11, allow_guard_holds=True) is output[0]
    clock[0] += 0.15
    # The next crop has reached the compositor but has not been shown.
    render(12, source_captured_at=100.12)
    assert dlg._frozen_live_frame(gen, 12, allow_guard_holds=True) is None


def test_texture_clock_expires_in_queue_before_virtual_camera(crop_gap, monkeypatch):
    dlg, clock, render = crop_gap
    output, decision = render(10, source_captured_at=99.2)
    assert output[2]
    raw = np.full_like(output[0], 137)
    sent = []
    dlg._live_running.set()
    dlg._live_render_job = (object(), dlg._live_swap_gen, raw, clock[0])
    monkeypatch.setattr(dlg, "_live_preview_throttled", lambda: True)
    monkeypatch.setattr(dlg.chk_virtual_cam, "isChecked", lambda: True)
    dlg._vcam = SimpleNamespace(
        submit=lambda frame, *, waiting: sent.append((frame, waiting)), clear_pending=lambda: None,
    )
    try:
        clock[0] += 0.21
        result = _LiveRenderResult(raw, output, decision, 100.0, 210.0, frame_seq=10)
        dlg._on_live_render_done("live-render", result, "")
        assert not dlg._live_swap_ready and dlg._last_pasted_seq == -1
        assert decision["reason"] == "expired_render" and decision["texture_age_ms"] == 1010.0
        assert len(sent) == 1 and sent[0][1]
        assert not np.shares_memory(sent[0][0], raw)
        assert not np.shares_memory(sent[0][0], output[0])
    finally:
        dlg._vcam = None


@pytest.mark.parametrize("missing", [
    {"mesh_landmarks": None, "mesh_view": None, "mesh_depth": None},
    {"generated_mesh": None}, {"crop_fit_offsets": None}, {"mesh_view": None},
    {"mesh_depth": np.full(478, np.nan, np.float32)}, {"alignment_method": "umeyama"},
    {"alignment_method": None},
])
def test_crop_gap_retains_verified_geometry_until_valid_replacement(crop_gap, missing):
    dlg, clock, render = crop_gap
    initial, info = render(10)
    assert initial[2] and info["fit_3d"]
    original = dlg._live_comp_texture
    clock[0] += 0.04
    held, info = render(11, **missing)
    assert dlg._live_comp_texture == original and not dlg._live_swap_fresh
    assert held[2] and info["fit_3d"] and info["seq_gap"] == 1
    assert info["texture_age_ms"] == 40.0 and not info.get("frame_sync_direct")
    np.testing.assert_allclose(initial[0], held[0], atol=1)
    clock[0] += 0.04
    recovered, info = render(12)
    assert recovered[2] and info["fit_3d"] and info["seq_gap"] == 0
    assert dlg._live_comp_texture[1] == 12


def test_crop_gap_never_promotes_unfitted_startup_or_resets_timeout(crop_gap):
    dlg, clock, render = crop_gap
    for seq in (10, 11):
        shown, info = render(seq, generated_mesh=None)
        assert not shown[2] and info["reason"] == "waiting_3d"
        assert dlg._live_comp_texture[0] != dlg._live_swap_gen
    assert render(12)[0][2]
    clock[0] += 0.04
    shown, info = render(13, tracked=False, mesh_landmarks=None)
    assert shown[2] and info["seq_gap"] == 1 and not info.get("fit_3d")
    clock[0] += 0.22
    shown, info = render(14, generated_mesh=None)
    assert not shown[2] and info["reason"] == "stale_profile"
    assert dlg._live_comp_texture[1] == 12
    assert not render(15, submit=False)[0][2]
    assert render(16)[0][2] and dlg._live_comp_texture[1] == 16


@pytest.mark.parametrize("missing", ["mesh", "pose", "invalid"])
def test_metric_gap_does_not_replace_pending_crop_or_renew_age(
    crop_gap, qtbot, tmp_path, monkeypatch, missing,
):
    dlg, clock, render = crop_gap
    assert render(10)[0][2]
    previous = dlg._live_neural_meta
    calls = []

    def swap(*args, **kwargs):
        calls.append(kwargs)
        return None, {"gate_reason": "invalid_metric_pose"}

    source = tmp_path / "mock-source.png"
    source.touch(exist_ok=False)
    monkeypatch.setattr(dlg, "_get_realtime_swapper", lambda *a, **kw: SimpleNamespace(swap=swap))
    dlg._live_running.set()
    raw = np.zeros((256, 256, 3), np.uint8)
    dlg._cam_frame_seq = 11
    dlg._det_latest = (11, raw, ((44, 44, 168, 168), 1.0, dlg._live_neural_prev_pts))
    dlg._live_mesh_latest = None if missing == "mesh" else (11, raw, previous["mesh_landmarks"])
    dlg._live_mesh_depth = previous["mesh_depth"]
    dlg._live_mesh_view = previous["mesh_view"]
    dlg._live_metric_pose = None if missing == "pose" else object()
    dlg._schedule_live_neural_swap(source)
    qtbot.waitUntil(lambda: not dlg._live_neural_busy, timeout=2000)
    assert len(calls) == int(missing == "invalid") and dlg._live_neural_meta is previous
    # The worker can skip a second pose while the render of an earlier
    # capture is still waiting. The first gap must remain visible to it.
    later = raw.copy()
    dlg._cam_frame_seq = 20
    dlg._det_latest = (20, later, dlg._det_latest[2])
    dlg._live_mesh_latest = None
    dlg._schedule_live_neural_swap(source)
    qtbot.waitUntil(lambda: not dlg._live_neural_busy, timeout=2000)
    clock[0] += 0.26
    shown, info = render(19, submit=False)
    assert not shown[2] and info["reason"] == "stale_profile"
    assert render(21)[0][2]
    clock[0] += 0.26
    assert render(22, submit=False)[0][2]


def test_metric_gap_survives_future_reply_and_restarts_after_it(crop_gap, qtbot, tmp_path, monkeypatch):
    dlg, clock, render = crop_gap
    assert render(10)[0][2]
    previous = dlg._live_neural_meta
    pts = dlg._live_neural_prev_pts
    donor = tmp_path / "synthetic.png"
    donor.touch(exist_ok=False)
    dlg._live_running.set()

    def swap(*args, **kwargs):
        return previous["face_crop"], {**previous, "landmarks": pts.tolist()}

    monkeypatch.setattr(dlg, "_get_realtime_swapper", lambda *a, **kw: SimpleNamespace(swap=swap))

    def submit(seq, complete):
        frame = np.zeros((256, 256, 3), np.uint8)
        dlg._cam_frame_seq = seq
        dlg._det_latest = (seq, frame, ((44, 44, 168, 168), 1.0, pts))
        dlg._live_mesh_latest = (seq, frame, previous["mesh_landmarks"]) if complete else None
        dlg._live_mesh_view = previous["mesh_view"]
        dlg._live_mesh_depth = previous["mesh_depth"]
        dlg._live_metric_pose = object() if complete else None
        dlg._schedule_live_neural_swap(donor)
        qtbot.waitUntil(lambda: not dlg._live_neural_busy, timeout=2000)

    submit(11, False)
    clock[0] += 0.26
    submit(20, True)
    submit(21, False)
    submit(22, False)
    assert not render(19, submit=False)[0][2]
    assert dlg._live_swap_fresh and dlg._live_comp_texture[1] == 10
    assert render(20, submit=False)[0][2] and dlg._live_comp_texture[1] == 20
    clock[0] += 0.26
    assert not render(21, submit=False)[0][2]
    submit(23, True)
    assert render(23, submit=False)[0][2] and dlg._live_comp_texture[1] == 23


def test_crop_gap_hand_cannot_extend_installed_texture_forever(crop_gap, monkeypatch, tmp_path, qtbot):
    dlg, clock, render = crop_gap
    assert render(10)[0][2]
    clock[0] += 0.8
    assert render(34, hand=True, generated_mesh=None)[0][2]
    clock[0] += 0.21
    shown, info = render(40, hand=True, generated_mesh=None)
    assert not shown[2] and info["reason"] == "stale_profile"
    assert dlg._live_comp_texture[1] == 10 and info["texture_age_ms"] == 1010.0
    assert not render(41, hand=True, submit=False)[0][2]
    # Retry once the installed patch expires even though the rejected reply
    # just finished. A missing synthetic donor stops the job before inference.
    monkeypatch.setenv("IMAGEGUARD_LIVE_HAND_PAUSE_MAX_S", "0.8")
    dlg._live_running.set()
    dlg._live_hand_blocks_model = True
    dlg._schedule_live_neural_swap(tmp_path / "missing.png")
    qtbot.waitUntil(lambda: not dlg._live_neural_busy, timeout=2000)
    assert dlg._live_neural_error
    assert render(42)[0][2] and dlg._live_comp_texture[1] == 42


def test_crop_gap_needs_one_actual_fitted_display_per_generation(crop_gap):
    dlg, _, render = crop_gap
    for seq in (10, 11):
        shown, info = render(seq, tracked=False)
        assert not shown[2] and info["reason"] == "waiting_3d"
    assert render(12, submit=False)[0][2]
    assert render(13, submit=False, tracked=False)[0][2]
    dlg._reset_live_swap()
    _setup_neural(dlg)
    assert not render(14, tracked=False)[0][2]


@pytest.mark.parametrize("metric", [False, True])
def test_busy_tracker_does_not_starve_unseen_metric_frames(qtbot, services, monkeypatch, metric):
    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    clock = [10.0]
    monkeypatch.setattr(live, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        _setup_neural(dlg)
        dlg._live_running.set()
        dlg._live_timer.start(60_000)
        frame = np.zeros((32, 40, 3), np.uint8)
        dlg._live_neural_result = frame
        dlg._live_metric_pose = object() if metric else None
        dlg._det_last_track_frame_ms = 59.0
        dlg._live_last_submit_at = clock[0] - 0.07
        det = ((5, 5, 15, 15), 1.0, np.zeros((5, 2), np.float32))
        mesh = np.zeros((478, 2), np.float32)
        submitted = []
        monkeypatch.setattr(dlg, "_prepare_live_compositor", lambda *_: (object(), ""))
        monkeypatch.setattr(dlg, "_submit_live_render",
                            lambda c, f, d, m, exact, seq, *a, **kw: submitted.append((int(f[0, 0, 0]), exact, seq)))
        for seq in (10, 12, 14):
            clock[0] += 0.067
            seen = np.full_like(frame, seq)
            dlg._det_latest = (seq, seen, det)
            dlg._live_mesh_latest = (seq, seen, mesh)
            dlg._live_mesh_captured_at = clock[0] - 0.081
            dlg._cam_latest_frame, dlg._cam_frame_seq, dlg._cam_latest_at = frame, seq + 2, clock[0]
            dlg._det_active_seq = seq + 2
            dlg._det_active_started = clock[0] - 0.012
            dlg._on_live_tick()
            dlg._on_live_tick()
        assert submitted == [(10, True, 10), (12, True, 12), (14, True, 14)]
    finally:
        dlg.close()


def test_active_detector_defers_stale_submit_within_budget_then_falls_back(
    qtbot, services, monkeypatch,
):
    from imageguard.evaluation import tracker_compositor as tracker
    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    now = [10.0]
    monkeypatch.setattr(live, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        _setup_neural(dlg)
        dlg._live_running.set()
        dlg._live_timer.start(60_000)
        seen = np.full((32, 40, 3), 100, np.uint8)
        latest = np.full_like(seen, 130)
        det = ((5, 5, 15, 15), 1.0, np.zeros((5, 2), np.float32))
        mesh = np.zeros((478, 2), np.float32)
        depth = np.ones(478, np.float32)
        dlg._live_neural_result = seen
        dlg._det_latest = (10, seen, det)
        dlg._live_mesh_latest = (10, seen, mesh)
        dlg._live_mesh_captured_at = now[0] - 0.05
        dlg._live_mesh_view = (0.0, 0.0, 1.0)
        dlg._live_mesh_depth = depth
        dlg._live_processed_seq = 10
        dlg._live_rendered_det_seq = 10
        dlg._live_mesh_wait_until = 0.0
        dlg._live_last_submit_at = now[0] - 0.05
        dlg._cam_latest_frame, dlg._cam_frame_seq, dlg._cam_latest_at = latest, 12, now[0]
        dlg._det_worker_stats = {"ms": 40.0}
        dlg._det_active_seq = 11
        dlg._det_active_started = now[0] - 0.020
        dlg._det_active_yunet = False
        dlg._det_last_track_frame_ms = 40.0
        submitted = []
        prepared = []
        monkeypatch.setattr(
            dlg, "_prepare_live_compositor", lambda seq: (prepared.append(seq), (object(), ""))[1]
        )
        monkeypatch.setattr(
            dlg, "_submit_live_render",
            lambda comp, frame, det_, mesh_, exact, seq, *_a, **kw: submitted.append(
                (frame, exact, seq)
            ),
        )
        monkeypatch.setattr(
            tracker,
            "correct_stale_pose_transform",
            lambda *_a: (det[2] + 1.0, np.eye(2, 3, dtype=np.float32)),
        )
        dlg._on_live_tick()
        assert submitted == [], "must wait for imminent exact mesh within budget"
        assert prepared, "must keep compositor/swap scheduling fed while deferring"

        # Detector still active but the wait budget is exhausted -> bounded fallback.
        now[0] += 0.30
        dlg._det_active_started = now[0] - 0.005
        dlg._live_last_submit_at = now[0] - 0.30
        dlg._on_live_tick()
        assert len(submitted) == 1
        assert submitted[0][0] is latest and submitted[0][1] is False
    finally:
        dlg.close()


def test_guard_hold_sends_frozen_swapped_frame_and_expires_at_250ms(
    qtbot, services, monkeypatch,
):
    import time

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        gen = dlg._live_swap_gen
        frozen = np.full((32, 40, 3), 155, np.uint8)
        raw = np.full_like(frozen, 210)
        now = time.perf_counter()
        dlg._last_pasted_frame = frozen
        dlg._last_pasted_at = now
        dlg._last_pasted_gen = gen
        dlg._live_comp_texture = (gen, 10, now)
        dlg._live_comp_has_mesh = True
        dlg._live_comp_has_depth = True
        dlg._live_comp_view = (0.0, 0.0, 1.0)
        dlg._profile_hold = (gen, 11)
        dlg._lens_hold = (gen, 11)
        dlg._last_lens_mesh = (gen, 1)
        assert dlg._frozen_live_frame(gen, 100) is None
        assert dlg._frozen_live_frame(gen, 100, allow_guard_holds=True) is frozen
        dlg._last_pasted_at = now - 0.30
        assert dlg._frozen_live_frame(gen, 100, allow_guard_holds=True) is None
        dlg._last_pasted_at = now

        dlg._live_running.set()
        dlg._live_render_job = (object(), gen, raw, 0.0)
        dlg._live_preview_throttled = lambda: True
        calls = []
        monkeypatch.setattr(
            dlg,
            "_send_virtual_camera",
            lambda out, **kw: calls.append((out, kw)),
        )
        result = _LiveRenderResult(
            raw=raw,
            output=(raw, "Tạm dừng ghép. Hãy để camera thấy rõ khuôn mặt.", False),
            decision={"compositor_state": "held", "reason": "lost_lenses"},
            started_at=0.0,
            swap_ms=1.0,
        )
        dlg._on_live_render_done("live-render", result, "")
        assert calls == [(frozen, {"allow_frozen": True})]
        assert result.decision["hold_frozen"] is True
        assert dlg._live_swap_ready is False
    finally:
        dlg.close()


@pytest.mark.parametrize("expired", [False, True])
def test_texture_clock_slow_preview_cannot_republish_after_marker_eviction(crop_gap, monkeypatch, expired):
    from threading import Event

    from imageguard.ui.widgets.live_demo_dialog import _LivePreview

    dlg, clock, render = crop_gap
    output, decision = render(10, source_captured_at=99.1 if expired else 99.9)
    assert output[2]
    raw = np.zeros_like(output[0])
    gen = dlg._live_swap_gen
    sent, displayed, started = [], [], []
    dlg._live_running.set()
    monkeypatch.setattr(dlg, "_send_virtual_camera", lambda frame, **kw: sent.append(frame))
    monkeypatch.setattr(dlg, "_live_preview_throttled", lambda: False)
    monkeypatch.setattr(dlg, "isMinimized", lambda: True)
    monkeypatch.setattr(dlg, "_start_live_preview_job", lambda result, meta: started.append(result.frame_seq))
    present = dlg._present_live_frame_impl

    def show(*args, **kwargs):
        displayed.append(True)
        return present(*args, **kwargs)

    monkeypatch.setattr(dlg, "_present_live_frame_impl", show)
    first = _LiveRenderResult(raw, output, decision, clock[0], 1.0, frame_seq=10)
    dlg._live_render_job = (object(), gen, raw, clock[0])
    dlg._on_live_render_done("live-render", first, "")
    dlg._live_preview_job = SimpleNamespace(cancelled=Event()), gen, 17
    for seq in range(11, 20):
        clock[0] += 0.04
        other = _LiveRenderResult(
            raw, (np.full_like(raw, seq), "", True), {"texture_origin": clock[0] - 0.03},
            clock[0], 1.0, frame_seq=seq,
        )
        dlg._live_render_job = (object(), gen, raw, clock[0])
        dlg._on_live_render_done("live-render", other, "")
    assert len(sent) == 10 and not any(image is output[0] for image in dlg._live_vcam_early_sent)
    dlg._on_live_preview_done("live-preview:17", (gen, first, _LivePreview(None)), "")
    assert len(sent) == 10 and sent[-1] is dlg._last_pasted_frame
    assert len(displayed) == int(not expired)
    assert started == [10, 19] and dlg._last_pasted_seq == 19


@pytest.mark.parametrize("change", [
    "same", "bounds", "dpr", "hud", "old_hud", "telemetry", "label", "other", "expired", "reset",
])
def test_frozen_preview_reuses_only_the_same_displayed_paste(
    qtbot, services, monkeypatch, change,
):
    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    clock = [20.0]
    monkeypatch.setattr(live, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    raw = np.zeros((48, 64, 3), np.uint8)
    paste = np.full_like(raw, 92)
    sent, jobs = [], []
    monkeypatch.setattr(dlg, "_send_virtual_camera", lambda img, **kw: sent.append((img, kw)))
    monkeypatch.setattr(dlg, "_maybe_kick_next_live_tick", lambda: None)
    monkeypatch.setattr(dlg, "_live_preview_throttled", lambda: False)
    monkeypatch.setattr(dlg, "_live_preview_bounds", lambda: (320, 240))
    monkeypatch.setattr(dlg._live_preview_pool, "start", jobs.append)
    dlg.chk_hud.setChecked(False)
    dlg._live_tick_count = 2
    gen = dlg._live_swap_gen
    dlg._live_comp_texture = gen, 10, 19.9
    try:
        first = _LiveRenderResult(
            raw, (paste, "", True), {"texture_origin": 19.9}, 20.0, 1.0, frame_seq=10,
        )
        dlg._live_render_job = object(), gen, raw, 20.0
        dlg._on_live_render_done("live-render", first, "")
        assert len(jobs) == 1
        preview = dlg._build_live_preview(
            raw, paste, bounds=(320, 240), tag="status" if change == "old_hud" else "",
            face=None, fps=30.0, refresh_telemetry=False,
            last_telemetry=(0., 0., 0., ""), pixel_ratio=1.0,
        )
        token = dlg._live_preview_job[2]
        dlg._on_live_preview_done(f"live-preview:{token}", (gen, first, preview), "")
        assert not dlg.lbl_live.pixmap().isNull()
        key = dlg.lbl_live.pixmap().cacheKey()
        if change == "bounds":
            monkeypatch.setattr(dlg, "_live_preview_bounds", lambda: (280, 210))
        elif change == "dpr":
            monkeypatch.setattr(dlg, "isVisible", lambda: True)
            monkeypatch.setattr(dlg.lbl_live, "devicePixelRatioF", lambda: 1.5)
        elif change == "hud":
            dlg.chk_hud.setChecked(True)
        elif change == "telemetry":
            dlg._live_tick_count = 6
        elif change == "label":
            dlg.lbl_live.setText("waiting")
        elif change == "other":
            dlg._last_pasted_frame = paste.copy()
        elif change == "reset":
            dlg._reset_live_swap()
            gen = dlg._live_swap_gen
            dlg._last_pasted_frame = paste
            dlg._last_pasted_gen, dlg._last_pasted_at = gen, 20.0
            dlg._live_comp_texture = gen, 10, 19.9

        clock[0] += 0.26 if change == "expired" else 0.04
        held = _LiveRenderResult(
            raw, (raw, "holding", False), {"compositor_state": "held"}, 20.0, 1.0, frame_seq=11,
        )
        dlg._live_render_job = object(), gen, raw, 20.0
        dlg._on_live_render_done("live-render", held, "")
        assert len(sent) == 2
        assert sent[-1][0] is (raw if change == "expired" else dlg._last_pasted_frame)
        assert dlg._last_pasted_at == 20.0
        if change == "same":
            assert len(jobs) == 1 and dlg._live_preview_job is None
            assert dlg.lbl_live.pixmap().cacheKey() == key
            assert dlg.lbl_warning.text() == "holding"
            assert not dlg._live_vcam_early_sent
        else:
            assert len(jobs) == 2
    finally:
        dlg._live_preview_job = None
        dlg.close()


def test_duplicate_frozen_frames_keep_distinct_early_send_markers(
    qtbot, services, monkeypatch,
):
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        gen = dlg._live_swap_gen
        frozen = np.full((32, 40, 3), 155, np.uint8)
        raw = np.zeros_like(frozen)
        dlg._last_pasted_frame = frozen
        dlg._last_pasted_at = time.perf_counter()
        dlg._last_pasted_gen = gen
        dlg._live_comp_texture = (gen, 10, dlg._last_pasted_at)
        dlg._live_running.set()
        dlg._live_preview_throttled = lambda: True
        calls = []
        monkeypatch.setattr(
            dlg, "_send_virtual_camera", lambda out, **kw: calls.append((out, kw))
        )
        decision = {"compositor_state": "held", "reason": "det_stale", "hold_frozen": True}
        for _ in range(2):
            dlg._live_render_job = (object(), gen, raw, 0.0)
            result = _LiveRenderResult(
                raw=raw, output=(frozen, "", False), decision=dict(decision),
                started_at=0.0, swap_ms=1.0,
            )
            dlg._on_live_render_done("live-render", result, "")
        assert len(calls) == 2
        assert all(img is frozen and kw == {"allow_frozen": True} for img, kw in calls)
        monkeypatch.setattr(dlg, "isMinimized", lambda: True)
        dlg._present_live_frame_impl(raw, (frozen, "", False), 0.0, None)
        dlg._present_live_frame_impl(raw, (frozen, "", False), 0.0, None)
        assert len(calls) == 2, "preview completion must not resend waiting board"
        assert dlg._live_vcam_early_sent == []
    finally:
        dlg.close()


def test_poll_virtual_camera_preserves_frozen_ready_false_frame(qtbot, services, monkeypatch):
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        frame = np.full((32, 40, 3), 120, np.uint8)

        class FakeVcam:
            def __init__(self, published):
                self.published = published

            def poll(self):
                return self.published

            def clear_pending(self):
                pass

            def close(self, timeout=0.5):
                return True

        dlg._live_swap_ready = False
        dlg._vcam = FakeVcam(
            PublishedVirtualFrame(
                frame=frame, waiting=False, device="OBS Virtual Camera", backend="obs"
            )
        )
        dlg._poll_virtual_camera()
        assert dlg._last_vcam_frame is frame
        assert "giữ khung ghép gần nhất" in dlg.lbl_virtual_cam.text()

        dlg._vcam = FakeVcam(
            PublishedVirtualFrame(
                frame=frame, waiting=True, device="OBS Virtual Camera", backend="obs"
            )
        )
        dlg._poll_virtual_camera()
        assert dlg._last_vcam_frame is None
        assert "đang chờ" in dlg.lbl_virtual_cam.text() or "chưa thấy mặt" in dlg.lbl_virtual_cam.text()
    finally:
        dlg.close()


@pytest.mark.parametrize("sent_newer", [False, True])
def test_camera_signal_obs_sequence_on_late_mesh(qtbot, services, monkeypatch, sent_newer):
    """Recover between successful pastes, never behind an image already sent."""
    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setattr(live, "time", SimpleNamespace(perf_counter=lambda: 100.0))
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    sent = []
    try:
        _setup_neural(dlg)
        dlg.chk_virtual_cam.setChecked(True)
        dlg._vcam = SimpleNamespace(
            poll=lambda: None, clear_pending=lambda: None, close=lambda **kw: True,
            submit=lambda image, *, waiting: sent.append((int(image[0, 0, 0]), waiting)),
        )
        dlg._live_running.set()
        dlg._live_timer.start(60_000)
        monkeypatch.setattr(dlg, "_maybe_kick_next_live_tick", lambda: None)
        monkeypatch.setattr(dlg, "_live_preview_throttled", lambda: True)
        monkeypatch.setattr(dlg, "_prepare_live_compositor", lambda *_: (object(), ""))
        gen = dlg._live_swap_gen
        raw = np.full((72, 128, 3), 200, np.uint8)

        def complete(seq, pasted):
            dlg._live_render_job = (object(), gen, raw, 100.0)
            out = np.full_like(raw, seq) if pasted else raw
            result = _LiveRenderResult(
                raw, (out, "", pasted), {"texture_origin": 99.94}, 100.0, 1.0, frame_seq=seq,
            )
            dlg._on_live_render_done("live-render", result, "")

        dlg._live_comp_texture = (gen, 7, 99.94)
        complete(7, True)
        dlg._live_processed_seq = 10
        complete(10, sent_newer)
        dlg._cam_latest_frame, dlg._cam_frame_seq, dlg._cam_latest_at = raw, 10, 99.99
        observed = raw.copy()
        dlg._live_neural_result = observed
        dlg._live_metric_pose = object()
        dlg._det_latest = (8, observed, ((5, 5, 15, 15), 1.0, np.zeros((5, 2), np.float32)))
        dlg._live_mesh_latest = (8, observed, np.zeros((478, 2), np.float32))
        dlg._live_mesh_captured_at = 99.92
        monkeypatch.setattr(dlg, "_submit_live_render", lambda *a, **kw: complete(a[5], True))
        dlg._on_live_tick()
        assert sent == ([(7, False), (10, False)] if sent_newer else [(7, False), (7, False), (8, False)])
        assert dlg._live_processed_seq == 10
    finally:
        dlg.close()


def test_camera_signal_reseeds_only_after_sustained_blackout(qtbot, services, monkeypatch):
    import queue

    from imageguard.evaluation import tracker_compositor
    from imageguard.forensics.ml import face_detect
    from imageguard.ui.widgets import live_demo_dialog as live

    inbox = queue.Queue()
    observed = []
    flow = []
    black = np.zeros((120, 200, 3), np.uint8)
    left = np.full_like(black, 70)
    right = np.full_like(black, 140)
    points = np.float32([[20, 20], [40, 20], [30, 30], [22, 36], [38, 36]])
    front = ((10, 20, 40, 40), 0.95, points)
    other = ((120, 20, 40, 40), 0.95, points + [110, 0])

    def read():
        image = inbox.get(timeout=15)
        return image is not None, image

    def detect(image, side):
        observed.append(int(image[0, 0, 0]))
        return [front if image is left else other]

    source = SimpleNamespace(read=read, isOpened=lambda: True, release=lambda: None)
    monkeypatch.setattr(live, "_open_capture", lambda _: source)
    monkeypatch.setattr(live, "_live_yunet_stride", lambda: 3)
    monkeypatch.setattr(live, "metric_pose_enabled", lambda: False)
    monkeypatch.setattr(live, "live_process_priority", lambda: live.contextlib.nullcontext())
    monkeypatch.setattr(face_detect, "detect_faces_details", detect)
    monkeypatch.setattr(tracker_compositor, "correct_stale_pose_transform", lambda *_: flow.append(True))
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg.chk_live_swap.setChecked(False)
    monkeypatch.setattr(dlg, "_submit_live_render", lambda *_a, **_kw: None)

    def push(seq, image, expected):
        inbox.put(image)
        qtbot.waitUntil(lambda: dlg._det_latest is not None and dlg._det_latest[0] == seq)
        assert dlg._det_latest[2] is expected

    def blackout(count):
        gen = dlg._live_swap_gen
        for _ in range(count):
            inbox.put(black)
        qtbot.waitUntil(lambda: dlg._live_swap_gen > gen)

    try:
        dlg.start_live_preview()
        push(1, left, front)
        blackout(live._LIVE_FOREGROUND_LOST_FRAMES - 1)
        push(2, right, None)
        blackout(live._LIVE_FOREGROUND_LOST_FRAMES)
        push(3, right, other)
        assert observed == [70, 140, 140] and not flow
    finally:
        dlg.stop_live_preview()
        inbox.put(None)
        qtbot.waitUntil(lambda: dlg._cam_reader_thread is None)
        dlg.close()


def test_camera_signal_black_warmup_loss_and_recovery(qtbot, services, monkeypatch):
    import queue

    from imageguard.ui.widgets import live_demo_dialog as live

    inbox = queue.Queue()
    sent = []
    frames = []
    black = np.zeros((72, 128, 3), np.uint8)
    black[0, 0] = 255
    good = np.full_like(black, 90)
    reads = []

    class Camera:
        def isOpened(self):
            return True

        def read(self):
            reads.append(1)
            item = inbox.get(timeout=10)
            return item is not None, item

        def release(self):
            pass

    monkeypatch.setattr(live, "_open_capture", lambda _: Camera())
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    monkeypatch.setattr(LiveDemoStudioDialog, "_det_worker", lambda *_: None)
    monkeypatch.setattr(live, "live_process_priority", lambda: live.contextlib.nullcontext())
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    monkeypatch.setattr(dlg, "_check_physical_camera", lambda: True)
    monkeypatch.setattr(dlg, "_requested_engine", lambda: "poisson")
    monkeypatch.setattr(dlg, "_prepare_live_compositor", lambda *_: (None, ""))
    monkeypatch.setattr(dlg, "_submit_live_render", lambda _, frame, *a, **kw: frames.append(frame))
    dlg.chk_live_swap.setChecked(True)
    dlg.chk_virtual_cam.setChecked(True)
    dlg._vcam = SimpleNamespace(
        poll=lambda: None, clear_pending=lambda: None, close=lambda **kw: True,
        submit=lambda image, *, waiting: sent.append((image, waiting)),
    )

    def feed(*images):
        target = len(reads) + len(images)
        for image in images:
            inbox.put(image)
        qtbot.waitUntil(lambda: len(reads) >= target)

    try:
        dlg.start_live_preview()
        qtbot.waitUntil(lambda: dlg._live_timer.isActive() and bool(reads))
        feed(black, black, black)
        assert dlg._cam_frame_seq == 0 and not frames and not sent
        feed(*([black] * 12))
        qtbot.waitUntil(lambda: "Camera trả ảnh đen" in dlg.lbl_telemetry.text())
        assert dlg._live_running.is_set() and dlg._cam_latest_frame is None
        assert len(sent) == 1 and sent[0][1] and sent[0][0] is not black
        feed(good)
        qtbot.waitUntil(lambda: len(frames) == 1)
        assert frames[0] is good and "ảnh đen" not in dlg.lbl_telemetry.text()
        old_gen = dlg._live_swap_gen
        dlg._last_pasted_frame = good
        dlg._last_vcam_frame = good
        dlg.btn_vcam_check.setEnabled(True)
        feed(black, good)
        qtbot.waitUntil(lambda: len(frames) == 2)
        assert dlg._live_swap_gen == old_gen and dlg._cam_frame_seq == 2
        assert len(sent) == 1
        dlg._live_model_failure = "GPU unavailable"
        feed(*([black] * 12))
        qtbot.waitUntil(lambda: len(sent) == 2)
        assert sent[-1][1] and dlg._live_fps == 0
        assert dlg._live_model_failure == "GPU unavailable"
        assert dlg._live_swap_gen > old_gen and dlg._last_pasted_frame is None
        assert dlg._last_vcam_frame is None and not dlg.btn_vcam_check.isEnabled()
        assert dlg._last_raw_frame is None and dlg._cam_latest_frame is None
        dlg._publish_live_detection(dlg._live_open_gen, 2, good, None, None)
        assert dlg._det_latest is None
        feed(good)
        qtbot.waitUntil(lambda: len(frames) == 3)
        assert dlg._cam_frame_seq == 3 and all(image is good for image in frames)
        dlg._on_live_cam_black(dlg._live_open_gen - 1, 128, 72)
        assert len(sent) == 2 and "ảnh đen" not in dlg.lbl_telemetry.text()
    finally:
        dlg.stop_live_preview()
        inbox.put(None)
        qtbot.waitUntil(lambda: dlg._cam_reader_thread is None)
        dlg.close()


def test_vcam_check_stable_while_holding_valid_paste(qtbot, services, monkeypatch):
    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    frame = np.full((72, 128, 3), 120, np.uint8)
    published = PublishedVirtualFrame(frame, False, "OBS Virtual Camera", "obs")
    submitted = []
    camera = SimpleNamespace(
        poll=lambda: published, clear_pending=lambda: None, close=lambda **kw: True,
        submit=lambda image, *, waiting: submitted.append((image, waiting)),
    )
    dlg._vcam = camera
    dlg.chk_virtual_cam.setChecked(True)
    checks = []
    monkeypatch.setattr(live, "_physical_camera_count", lambda: 2)
    monkeypatch.setattr(dlg._vcam_pool, "start", checks.append)
    try:
        # A held paste was actually published. Readiness of the next render
        # must not change whether we can check the confirmed OBS output.
        for ready in [True, False] * 30:
            dlg._live_swap_ready = ready
            dlg._poll_virtual_camera()
            assert dlg._last_vcam_frame is frame
            assert dlg.btn_vcam_check.isEnabled()
        dlg.btn_vcam_check.click()
        assert len(checks) == 1
        for ready in (True, False, True):
            dlg._live_swap_ready = ready
            dlg._poll_virtual_camera()
            assert not dlg.btn_vcam_check.isEnabled()
        dlg._on_vcam_check_failed("test")
        assert dlg.btn_vcam_check.isEnabled()
        # The previous send completes after tracking loss. The new board is
        # queued, so that delayed success must not make the old paste usable.
        dlg.chk_live_swap.setChecked(True)
        dlg._live_swap_ready = False
        dlg._send_virtual_camera(frame)
        assert submitted[-1][1] and submitted[-1][0] is not frame
        dlg._poll_virtual_camera()
        assert dlg._last_vcam_frame is None
        assert not dlg.btn_vcam_check.isEnabled()
        published = PublishedVirtualFrame(frame, True, "OBS Virtual Camera", "obs")
        dlg._poll_virtual_camera()
        assert dlg._last_vcam_frame is None
        assert not dlg.btn_vcam_check.isEnabled()
        dlg.btn_vcam_check.click()
        assert len(checks) == 1
        dlg._live_swap_ready = True
        dlg._send_virtual_camera(frame)
        assert not submitted[-1][1]
        assert not dlg.btn_vcam_check.isEnabled()
        published = PublishedVirtualFrame(frame, False, "OBS Virtual Camera", "obs")
        dlg._poll_virtual_camera()
        assert dlg.btn_vcam_check.isEnabled()
        dlg.chk_virtual_cam.setChecked(False)
        assert not dlg.btn_vcam_check.isEnabled()
        assert dlg._last_vcam_frame is None
    finally:
        dlg.close()


def test_vcam_check_stable_late_paste_after_wait_and_recovery(qtbot, services, monkeypatch):
    from queue import Queue

    from imageguard.evaluation import virtual_camera as vc

    sends, releases = Queue(), Queue()

    class Sender:
        device, backend = "OBS Virtual Camera", "obs"

        def __init__(self, w, h, fps):
            self.width, self.height = w, h

        def send(self, image, *, pace):
            sends.put(image)
            releases.get(timeout=5)

        def close(self):
            pass

    monkeypatch.setattr(vc, "VirtualCameraSender", Sender)
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg.chk_live_swap.setChecked(True)
    dlg.chk_virtual_cam.setChecked(True)
    old = np.full((72, 128, 3), 120, np.uint8)
    fresh = np.full_like(old, 170)
    try:
        dlg._live_swap_ready = True
        dlg._send_virtual_camera(old)
        assert sends.get(timeout=5) is old
        dlg._live_swap_ready = False
        dlg._send_virtual_camera(old)
        dlg._live_swap_ready = True
        dlg._send_virtual_camera(fresh)
        releases.put(None)
        assert sends.get(timeout=5) is fresh
        dlg._poll_virtual_camera()
        assert dlg._last_vcam_frame is None
        assert not dlg.btn_vcam_check.isEnabled()
        releases.put(None)

        def received():
            dlg._poll_virtual_camera()
            return dlg.btn_vcam_check.isEnabled()

        qtbot.waitUntil(received)
        assert dlg._last_vcam_frame is fresh
    finally:
        releases.put(None)
        dlg.close()


def test_vcam_check_stable_status_height(qtbot, services, monkeypatch):
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    frame = np.zeros((720, 1280, 3), np.uint8)
    published = PublishedVirtualFrame(frame, False, "OBS Virtual Camera", "obs")
    dlg._vcam = SimpleNamespace(
        poll=lambda: published, clear_pending=lambda: None, close=lambda **kw: True,
    )
    try:
        heights = []
        for ready in (True, False):
            dlg._live_swap_ready = ready
            dlg._poll_virtual_camera()
            label = dlg.lbl_virtual_cam
            heights.append([label.heightForWidth(w) for w in range(360, 980, 20)])
        assert heights[0] == heights[1]
        assert "giữ khung ghép gần nhất" in label.text()
        assert label.toolTip() == label.text()
    finally:
        dlg.close()


def test_provider_style_only_changes_with_state(qtbot, services, monkeypatch):
    from imageguard.ui.widgets.live_demo_dialog import _LivePreview

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        _setup_neural(dlg)
        dlg._live_rt_engine_info = {"effective": "hyperswap"}
        snap = {"state": "ready", "provider_choice": "cuda"}
        monkeypatch.setattr(dlg._live_model_process, "warm_status", lambda: snap)
        pill = dlg.lbl_rt_ep
        original = pill.setStyleSheet
        writes = []

        def apply(style):
            writes.append(style)
            original(style)

        monkeypatch.setattr(pill, "setStyleSheet", apply)
        raw = np.zeros((64, 80, 3), np.uint8)

        def present(provider, ms):
            dlg._live_neural_meta = {
                "providers": {"hyperswap": [provider]}, "generator_ms": ms,
            }
            dlg._present_live_frame_impl(raw, (raw, "", False), time.perf_counter(), _LivePreview(None))

        present("CUDAExecutionProvider", 31)
        assert "#dcfce7" in pill.styleSheet()
        writes.clear()
        present("CUDAExecutionProvider", 31)
        present("CUDAExecutionProvider", 34)
        assert "CUDA · 34 ms" in pill.text()
        assert not writes

        present("CPUExecutionProvider", 350)
        assert "#fee2e2" in pill.styleSheet() and "CPU" in pill.text()
        dlg._live_model_failure = "provider failed"
        present("CUDAExecutionProvider", 34)
        assert "LỖI PROVIDER" in pill.text() and len(writes) == 1
        dlg._live_model_failure = ""
        snap.update(state="warming", stage="trt_compile", elapsed_ms=1000)
        present("CUDAExecutionProvider", 35)
        snap["elapsed_ms"] = 2000
        present("CUDAExecutionProvider", 35)
        assert "TensorRT · 2 s" in pill.text() and "#fef3c7" in pill.styleSheet()
        assert len(writes) == 2
        snap.update(state="ready", stage="")
        present("CUDAExecutionProvider", 36)
        assert len(writes) == 3 and "#dcfce7" in pill.styleSheet()
        # Another UI action can replace the stylesheet between two frames.
        original("")
        present("CUDAExecutionProvider", 36)
        assert len(writes) == 4 and "#dcfce7" in pill.styleSheet()
    finally:
        dlg.close()


@pytest.mark.parametrize("queued,pasted", [(True, True), (True, False), (False, True), (False, False)])
def test_telemetry_uses_displayed_fit_without_waiting_for_next_render(
    qtbot, services, monkeypatch, queued, pasted,
):
    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    monkeypatch.setattr(live, "metric_pose_enabled", lambda: True)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)

    class BusyCompositor:
        def __enter__(self):
            pytest.fail("preview waited on the next render")

        def __exit__(self, *_args):
            pass

    try:
        _setup_neural(dlg)
        dlg.chk_hud.setChecked(False)
        dlg._live_tick_count = 6
        frame = np.full((64, 80, 3), 100, np.uint8)
        fit = {"fit_3d": True, "sh_relight": True, "seq_gap": 3, "yaw_deg": -12.0}
        # Another result has arrived while the preview job was building.
        dlg._live_fit_debug = {"fit_3d": False} if queued else fit
        dlg._live_neural_meta = {"yaw_deg": 38.0, "generator_ms": 97.0}
        monkeypatch.setattr(dlg, "_send_virtual_camera", lambda *_a, **_kw: None)
        output = (frame, "", pasted)
        with monkeypatch.context() as held:
            held.setattr(dlg, "_comp_lock", BusyCompositor())
            if queued:
                preview = live._LivePreview(dlg._bgr_to_rgb32_qimage(frame), (100.0, 0.0, 10.0, ""))
                job = SimpleNamespace(cancelled=SimpleNamespace(is_set=lambda: False))
                dlg._live_preview_job = job, dlg._live_swap_gen, 19
                result = _LiveRenderResult(frame, output, fit, time.perf_counter(), 1.0, frame_seq=12)
                dlg._on_live_preview_done("live-preview:19", (dlg._live_swap_gen, result, preview), "")
            else:
                dlg._present_live_frame_impl(frame, output, time.perf_counter(), None)
        status = dlg.lbl_telemetry.text()
        assert "Yaw=38" not in status
        for expected in ("3DMM Fit", "SH 3D", "Yaw=-12", "gap=3 khung"):
            assert (expected in status) == pasted
    finally:
        dlg.close()


def test_pasted_frame_clears_stale_warning_text(qtbot, services, monkeypatch):
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        frame = np.full((120, 160, 3), 110, np.uint8)
        dlg.chk_live_swap.setChecked(False)
        dlg.chk_virtual_cam.setChecked(False)
        dlg.chk_hud.setChecked(False)
        dlg._swap_error_msg = ""
        dlg._live_telemetry_vals = (110.0, 0.0, 20.0, "")
        dlg._live_face = ((10, 10, 40, 40), np.zeros((5, 2), np.float32))
        dlg.lbl_warning.setText("Tạm dừng ghép. Hãy quay mặt về phía camera.")
        monkeypatch.setattr(dlg, "_set_pixmap_fit", lambda *_a, **_k: None)
        dlg._present_live_frame_impl(frame, (frame, "", True), 0.0, None)
        assert dlg.lbl_warning.text() == ""
    finally:
        dlg.close()
