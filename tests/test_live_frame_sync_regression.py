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


@pytest.mark.parametrize("busy,seq", [(False, 12), (True, 12), (True, 11)])
def test_late_mesh_dispatch_without_another_capture(delayed_detector, qtbot, busy, seq):
    dlg, publish, calls, prepares = delayed_detector
    if busy:
        dlg._live_render_job = object()
    dlg._on_live_tick()
    qtbot.waitUntil(lambda: not dlg._live_neural_busy)
    assert dlg._live_render_input_seq == 12 and not calls

    expected = publish(seq)
    assert len(calls) == 1
    assert all(got is want for got, want in zip(calls[0], expected, strict=True))
    assert dlg._live_neural_meta["source_seq"] == seq
    # A fast model completion also wakes this slot, without a new detection.
    dlg._on_live_det_ready(dlg._live_open_gen)
    qtbot.waitUntil(lambda: not dlg._live_neural_busy)
    assert len(calls) == len(prepares) == 1


@pytest.mark.parametrize("case", ["expired", "future", "lag", "lost", "minimized", "hand", "stopped"])
def test_late_mesh_dispatch_respects_guards(delayed_detector, qtbot, monkeypatch, case):
    dlg, publish, calls, prepares = delayed_detector
    dlg._live_render_job = object()
    dlg._on_live_tick()
    qtbot.waitUntil(lambda: not dlg._live_neural_busy)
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


@pytest.mark.parametrize(
    "pasted,reset,exact_seq,expected",
    [(True, False, 8, []), (True, False, 10, [10]), (False, False, 8, [8]), (True, True, 8, [8])],
)
def test_pasted_sequence_blocks_rewind_but_allows_recovery(
    qtbot, services, monkeypatch, pasted, reset, exact_seq, expected,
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


def test_exact_mesh_is_rendered_after_stale_camera_watermark(qtbot, services, monkeypatch):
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
