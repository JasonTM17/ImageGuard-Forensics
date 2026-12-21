import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tools.benchmark import (
    ReplayCapture,
    RunObserver,
    decode_clip,
    face_view_gray,
    flex_jitter,
    weighted_error,
)
from tools.debug_overlay import Observation, TraceRecorder, render_panel


@pytest.mark.parametrize("available", [1, 5])
def test_decode_clip_counts_frames_even_if_seek_silently_jumps(monkeypatch, available):
    class Capture:
        pos = 0
        released = False

        def isOpened(self):
            return True

        def get(self, prop):
            assert prop == cv2.CAP_PROP_FPS
            return 30

        def set(self, prop, target):
            # A compressed stream may jump to a different keyframe and still report success.
            self.pos = 0
            return True

        def grab(self):
            self.pos += 1
            return self.pos <= available

        def read(self):
            return self.grab(), np.full((2, 2, 3), self.pos - 1, np.uint8)

        def release(self):
            self.released = True

    capture = Capture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: capture)
    case = {"first": 3, "count": 2}
    if available < 3:
        with pytest.raises(ValueError, match="frame 1 "):
            decode_clip(Path("sample.avi"), case, 2, 2)
    else:
        frames, fps, timings = decode_clip(Path("sample.avi"), case, 2, 2)
        assert [frame[0, 0, 0] for frame in frames] == [3, 4]
        assert fps == 30 and len(timings) == 2
    assert capture.released


def test_static_jitter_reports_each_coordinate_and_handles_empty_data() -> None:
    first = np.zeros((5, 2))
    last = first.copy()
    last[0] = (6.0, 8.0)
    result = flex_jitter([first.tolist(), last.tolist()])

    assert result["n"] == 2
    assert result["keypoints"]["eye_left"] == {"sd_x_px": 3, "sd_y_px": 4, "radial_sd_px": 5}
    assert result["keypoints"]["nose"]["radial_sd_px"] == 0
    assert result["rms_px"] == pytest.approx(np.sqrt(5.0), abs=0.001)
    assert flex_jitter([])["rms_px"] is None


def test_expression_error_keeps_closed_samples_without_dividing_by_zero() -> None:
    assert weighted_error([(0.0, 0.04), (0.10, 0.20)]) == {"n": 2, "percent": 140.0}
    assert weighted_error([(0.0, 0.04)]) == {"n": 1, "percent": None}


def test_region_flicker_follows_the_camera_and_isolates_a_single_brow() -> None:
    from tools.benchmark import QualitySample, region_residuals

    mesh = np.zeros((478, 2), np.float32)
    mesh[[46, 55, 285, 276, 33, 133, 362, 263, 61, 291]] = [
        (30, 24), (60, 24), (90, 24), (120, 24), (30, 52), (60, 52), (90, 52), (120, 52),
        (50, 100), (100, 100),
    ]
    raw = np.full((140, 160, 3), 150, np.uint8)
    out = raw.copy()
    out[20:28, 30:60] = 50
    first = region_residuals(QualitySample(0, 1, 0, raw, out), mesh)
    moved = np.roll(out, 8, axis=1)
    second = region_residuals(QualitySample(1, 2, 0.04, raw, moved), mesh + [8, 0])
    assert len(first) == len(second) == 5
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
        assert bool(np.any(first[key])) == (key == "brow_left")
    assert first["brow_left"].min() == -100
    mesh[46] = (-5, 24)
    mesh[61] = np.nan
    assert set(region_residuals(QualitySample(2, 3, 0.08, raw, out), mesh)) == {
        "brow_right", "eye_left", "eye_right",
    }


def test_region_report_distinguishes_new_face_from_reuse_and_missing_clock() -> None:
    from tools.benchmark import summarize_regions

    rows = [{"first": i, "second": i + 1, "region_luma": {"mouth": 3.0 + i}} for i in range(3)]
    rows.append({"first": 3, "second": 4})
    frames = {i: {"crop_source_serial": s, "crop_capture_to_pasted_ms": age}
              for i, (s, age) in enumerate([(1, 30), (1, 70), (3, 40), (4, None)])}
    groups = summarize_regions(rows, frames)
    assert groups["reused"]["mouth"]["p50"] == 3
    assert groups["changed"]["mouth"]["p50"] == 4
    assert groups["unknown"]["mouth"]["p50"] == 5
    assert groups["unknown"]["mouth"]["n"] == 1
    assert groups["changed"]["brow_left"]["n"] == 0


def test_motion_compensation_reuses_current_camera_geometry() -> None:
    mesh = np.zeros((478, 2), dtype=np.float32)
    mesh[[33, 133, 362, 263, 6, 168]] = [(25, 42), (47, 42), (81, 42), (103, 42), (64, 60), (64, 40)]
    source = np.random.default_rng(11).integers(0, 256, (160, 160, 3), dtype=np.uint8)
    offset = np.float32((12, 7))
    shifted = cv2.warpAffine(source, np.float32(((1, 0, 12), (0, 1, 7))), (160, 160))

    np.testing.assert_array_equal(face_view_gray(source, mesh), face_view_gray(shifted, mesh + offset))


def test_replay_allocates_unique_raw_frames_and_excludes_warmup() -> None:
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    capture = ReplayCapture([frame, frame], fps=120)
    try:
        ok, warmup = capture.read()
        assert ok and capture.mark(warmup).index is None
        capture.start_recording(0)
        _, first = capture.read()
        _, second = capture.read()
        assert first is not second
        assert (capture.mark(first).index, capture.mark(second).index) == (0, 1)
        assert capture.mark(frame) is None
        assert capture.read() == (False, None)
        assert capture.read_count == 2
        assert capture.ended_at > capture.started_at
    finally:
        capture.release()


def test_overlay_renders_known_masks_without_repainting_unavailable_masks(tmp_path) -> None:
    image = np.zeros((72, 128, 3), dtype=np.uint8)
    sample = Observation(3, 10, image, None, None)
    sample.place_mask("alpha", np.ones((25, 25), np.float32), 30, 20)
    path = tmp_path / "frame.npz"
    np.savez_compressed(path, raw=image, output=image, alpha=np.uint8(sample.masks["alpha"] * 255))
    index = {"file": path.name, "index": 3, "model_gap": 1, "latency_ms": 25.0,
             "paste_ms": 3.0, "model_stages": {"align": 1.2}}

    panel = render_panel(tmp_path, index, "alpha")
    plain = render_panel(tmp_path, index, "alpha", overlay=False)
    absent = render_panel(tmp_path, index, "glasses_rim")
    assert panel.shape == (396, 1320, 3)
    assert np.count_nonzero(panel[47:335, 539:1051]) > 0
    np.testing.assert_array_equal(plain[47:335, 539:1051], absent[47:335, 539:1051])


def test_trace_captures_held_frame_and_recovery_inside_sampling_interval(tmp_path) -> None:
    trace = TraceRecorder(tmp_path / "trace", stride=12, limit=3)
    raw = np.zeros((72, 128, 3), np.uint8)
    mesh = np.ones((478, 2), np.float32)
    for i, state in enumerate(("pasted", "held", "held", "pasted", "held")):
        ok = state == "pasted"
        info = {"compositor_state": state, "reason": state if ok else "stale_profile", "seq_gap": 4 if ok else 12}
        out = raw + 20 if ok else raw
        with trace.observe(i, i + 10, raw, None, mesh if ok else None):
            trace.finish(((out, "", ok), info))
        trace.publish(i, out, 55.0)
    trace.close()
    rows = json.loads((trace.path / "index.json").read_text())
    assert [r["index"] for r in rows] == [0, 1, 3]
    assert rows[1]["reason"] == "stale_profile" and rows[1]["state"] == "held"
    assert not rows[1]["exact_mesh"] and rows[2]["exact_mesh"]
    with np.load(trace.path / rows[1]["file"], allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored["raw"], stored["output"])
        assert "aligned" not in stored and "hand_change" not in stored
    assert render_panel(trace.path, rows[1]).shape == (396, 1320, 3)


def test_trace_saves_only_the_hand_pixels_changed_after_composition(tmp_path) -> None:
    trace = TraceRecorder(tmp_path / "trace")
    raw = np.zeros((72, 128, 3), np.uint8)
    out = raw + 130
    info = {"compositor_state": "pasted", "seq_gap": 2}
    with trace.observe(5, 10, raw, None, None):
        trace.finish(((out, "", True), info))
    # The hand step mutates the private output and decision after compose returns.
    out[10:20, 40:55] = 0
    info.update(hand_pixels=150, hands=1, hand_ms=24.5)
    trace.publish(5, out, 56.0)
    trace.close()
    row, = json.loads((trace.path / "index.json").read_text())
    assert row["hands"] == 1 and row["hand_ms"] == 24.5 and row["hand_pixels"] == 150
    with np.load(trace.path / row["file"], allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored["output"], out)
        np.testing.assert_array_equal(stored["before_hand"], raw + 130)
        np.testing.assert_array_equal(stored["hand_change"], np.uint8(out[:, :, 0] == 0) * 255)
    assert render_panel(trace.path, row, "hand_change").shape == (396, 1320, 3)


def test_trace_same_capture_refinement_keeps_depth_only_on_exact_mesh(tmp_path) -> None:
    trace = TraceRecorder(tmp_path / "trace")
    raw = np.zeros((48, 64, 3), np.uint8)
    mesh = np.ones((478, 2), np.float32)
    view = (0.6, 0.0, 0.8)
    depth = np.arange(478, dtype=np.float32)
    for exact in (False, True):
        info = {"compositor_state": "pasted" if exact else "held"}
        out = raw + 10 if exact else raw
        with trace.observe(7, 16, raw, None, mesh if exact else None, view=view, depth=depth):
            trace.finish(((out, "", exact), info))
        trace.publish(7, out, 40.0)
    trace.close()
    first, second = json.loads((trace.path / "index.json").read_text())
    assert first["file"] != second["file"]
    with np.load(trace.path / first["file"], allow_pickle=False) as prior:
        assert not {"depth", "mesh", "view"}.intersection(prior.files)
        np.testing.assert_array_equal(prior["output"], raw)
    with np.load(trace.path / second["file"], allow_pickle=False) as current:
        np.testing.assert_array_equal(current["depth"], depth)
        np.testing.assert_allclose(current["view"], view)
        np.testing.assert_array_equal(current["output"], raw + 10)


def test_overlay_preserves_the_aspect_ratio_of_face_only_captures(tmp_path) -> None:
    face = np.full((160, 160, 3), 200, np.uint8)
    np.savez_compressed(tmp_path / "face.npz", raw=face, output=face, before_hand=face)
    entry = {"file": "face.npz", "index": 3, "model_gap": 2, "latency_ms": 38.0,
             "paste_ms": 6.0, "model_stages": {}}
    panel = render_panel(tmp_path, entry, "hand_change")
    for x, w, h in ((14, 512, 288), (539, 512, 288), (1059, 256, 144)):
        area = panel[47:47 + h, x:x + w]
        assert np.count_nonzero(area[h // 2, :, 0] == 200) == h
        assert np.count_nonzero(area[:, w // 2, 0] == 200) == h


def test_trace_expands_only_render_space_masks_on_a_closeup(tmp_path) -> None:
    from imageguard.evaluation.tracker_compositor import _expand_face_layer

    trace = TraceRecorder(tmp_path / "trace")
    raw = np.zeros((81, 127, 3), np.uint8)
    small = np.ones((11, 15), np.float32)
    _, layer, region = _expand_face_layer(small, small, 80, 50, 0.75, raw.shape[:2], (61, 95))
    native = np.zeros(raw.shape[:2], np.float32)
    native[region] = layer
    with trace.observe(2, 7, raw, None, None):
        sample = trace._current
        for key in ("eyes", "mouth", "cheeks"):
            sample.place_mask(key, small, 80, 50)
        sample.place_mask("alpha", native, 0, 0)
        trace.finish(((raw.copy(), "", True), {"compositor_state": "pasted", "render_scale": 0.75}))
    trace.publish(2, raw, 50)
    trace.close()
    with np.load(trace.path / "frame-00002.npz", allow_pickle=False) as stored:
        for key in ("alpha", "eyes", "mouth", "cheeks"):
            np.testing.assert_array_equal(stored[key], np.rint(native * 255).astype(np.uint8))


@pytest.mark.parametrize("generation,seq,expected", [(1, 7, "no_mesh"), (1, 8, None), (0, 7, None)])
def test_mesh_status_reason_belongs_to_the_observed_capture(generation, seq, expected):
    cap = ReplayCapture([np.zeros((4, 4, 3), np.uint8)], fps=30)
    cap.start_recording(0)
    _, raw = cap.read()
    probe = RunObserver(cap, 1)
    dlg = SimpleNamespace(
        _live_open_gen=1, _det_worker_stats={"generation": generation, "seq": 7, "ms": 2.3, "mesh_status": "no_mesh"},
        _publish_live_detection=lambda *_: None, _compose_live_frame=None,
        _present_live_frame_impl=None, _live_model_process=SimpleNamespace(swap=None),
    )
    probe.attach(dlg)
    dlg._publish_live_detection(1, seq, raw, None, None)
    assert probe.detections[0]["mesh_status"] == expected
    assert probe.detections[0]["ms"] == (2.3 if expected else None)
    cap.release()


def test_held_refinement_clears_old_fit_points_and_keeps_actual_mesh_status() -> None:
    frame = np.zeros((40, 60, 3), np.uint8)
    cap = ReplayCapture([frame], fps=30)
    cap.start_recording(0)
    _, raw = cap.read()
    states = iter(["pasted", "held"])

    def compose(*args):
        stage = next(states)
        return (raw, "", stage == "pasted"), {"compositor_state": stage}

    dlg = SimpleNamespace(
        _publish_live_detection=None, _compose_live_frame=compose, _present_live_frame_impl=None,
        _live_model_process=SimpleNamespace(swap=None),
    )
    RunObserver(cap, 1).attach(dlg)
    comp = SimpleNamespace(_last_pts=np.ones((5, 2)))
    dlg._compose_live_frame(comp, 1, raw, None, None, False, 1)
    assert cap.mark(raw).fit_points is not None
    dlg._compose_live_frame(comp, 1, raw, None, np.zeros((478, 2)), True, 1)
    assert cap.mark(raw).exact_mesh
    assert cap.mark(raw).fit_points is None
    cap.release()


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("closed_early", [False, True])
def test_replay_cleanup_waits_only_for_private_model(shared, closed_early):
    from tools.benchmark import _replay_session

    steps = []
    model = SimpleNamespace(close=lambda *, wait: steps.append(("model", wait)))

    def stop():
        steps.append("stopped")
        if not shared:
            dlg._live_model_process = SimpleNamespace(close=lambda **_: pytest.fail("replacement"))

    def close():
        steps.append("closed")
        # The dialog clears its borrowed flag as it returns the shared model.
        dlg._live_model_shared = False

    dlg = SimpleNamespace(
        _live_model_shared=shared, _live_model_process=model,
        stop_live_preview=stop, close=close,
    )
    cap = SimpleNamespace(release=lambda: steps.append("released"))
    app = SimpleNamespace(processEvents=lambda: steps.append("events"))
    with _replay_session(dlg, cap, app):
        if closed_early:
            dlg.close()
    expected = ["stopped", "closed", "released", "events"]
    if closed_early:
        expected.insert(0, "closed")
    assert steps == (expected if shared else [*expected, ("model", True)])


def test_detector_timings_ignore_inactive_stages_and_stale_captures():
    cap = ReplayCapture([np.zeros((2, 2, 3), np.uint8)] * 3, fps=30)
    cap.start_recording(0)
    frames = [cap.read()[1] for _ in range(3)]
    cap.release()
    dlg = SimpleNamespace(
        _live_open_gen=1, _publish_live_detection=lambda *_: None, _compose_live_frame=None,
        _present_live_frame_impl=None, _live_model_process=SimpleNamespace(swap=None),
    )
    probe = RunObserver(cap, 1)
    probe.attach(dlg)
    for frame, seq, timings in zip(frames, (7, 8, 9), ((8, 0, 11), (0, 2, 12), (9, 3, 13)), strict=True):
        yunet, flow, mesh = timings
        dlg._det_worker_stats = {
            "generation": 1, "seq": min(seq, 8), "ms": yunet + flow + mesh,
            "yunet_ms": yunet, "flow_ms": flow, "mesh_ms": mesh,
        }
        dlg._publish_live_detection(1, seq, frame, None, None)
    assert probe.stages["detect"] == [19, 14]
    assert probe.stages["detect_yunet"] == [8]
    assert probe.stages["detect_flow"] == [2]
    assert probe.stages["detect_mesh"] == [11, 12]


def test_model_stages_keep_overlapping_fit_times_and_skip_missing_observations():
    cap = ReplayCapture([np.zeros((2, 2, 3), np.uint8)] * 2, fps=30)
    _, warmup = cap.read()
    cap.start_recording(0)
    _, current = cap.read()
    _, missing = cap.read()
    cap.release()
    timings = {
        "generated_fit_ms": 15.5, "fit_wait_ms": 0.0,
        "organ_sync_ms": 2.6, "surface_fit_ms": 3.1, "postprocess_ms": 16.2,
    }
    dlg = SimpleNamespace(
        _publish_live_detection=None, _compose_live_frame=None, _present_live_frame_impl=None,
        _live_model_process=SimpleNamespace(swap=lambda raw: (raw, timings if raw is not missing else {})),
    )
    probe = RunObserver(cap, 1)
    probe.attach(dlg)
    for frame in (warmup, current, missing):
        dlg._live_model_process.swap(frame)
    assert len(probe.models) == 2
    for stage, duration in (
        ("generated_fit", 15.5), ("fit_wait", 0.0), ("organ_sync", 2.6),
        ("surface_fit", 3.1), ("model_color", 16.2),
    ):
        assert probe.stages[stage] == [duration]
        assert probe.models[0]["stage_ms"][stage] == duration
        assert stage not in probe.models[1]["stage_ms"]


def test_crop_clock_uses_actual_source_across_warmup_drops_reuse_and_drain(monkeypatch) -> None:
    from tools import benchmark

    frame = np.zeros((2, 2, 3), np.uint8)
    cap = ReplayCapture([frame] * 5, fps=1000)
    _, warm = cap.read()
    cap.start_recording(0)
    first, skipped, second, third, late = [cap.read()[1] for _ in range(5)]
    for raw, stamp in zip([warm, first, skipped, second, third, late], [9.9, 10, 10.01, 10.2, 10.3, 10.4], strict=True):
        cap.mark(raw).captured_at = stamp
    cap.release()
    cap.started_at, cap.ended_at = 10, 10.5
    probe = RunObserver(cap, 1)
    key = 0

    def publish(*args):
        nonlocal key
        key += 1

    pixmap = SimpleNamespace(cacheKey=lambda: key, isNull=lambda: False)
    dlg = SimpleNamespace(
        _publish_live_detection=None, _present_live_frame_impl=publish, _live_swap_ready=True,
        lbl_live=SimpleNamespace(pixmap=lambda: pixmap),
        _live_model_process=SimpleNamespace(swap=lambda raw: (raw, {})),
        _compose_live_frame=lambda *args: ((frame, "", True), {"compositor_state": "pasted", "seq_gap": gap}),
    )
    probe.attach(dlg)
    monkeypatch.setattr(benchmark, "time", SimpleNamespace(perf_counter=lambda: now))
    for raw, now in [(warm, 9.99), (skipped, 10.15), (third, 10.37), (late, 10.48)]:
        dlg._live_model_process.swap(raw)
    comp = SimpleNamespace(_last_pts=None)
    for raw, gap, now in [(first, 1, 10.05), (second, 1, 10.25), (second, 1, 10.26),
                          (third, 2, 10.36), (third, 0, 10.39), (late, 0, 10.51)]:
        rendered, _ = dlg._compose_live_frame(comp, 1, raw, None, None, False, cap.mark(raw).serial)
        dlg._present_live_frame_impl(raw, rendered, 0, None)
    stats = probe.crop_clock()
    assert probe.duplicates == 2
    assert stats["crop_capture_to_pasted_ms"]["n"] == 4
    assert stats["crop_warmup_pastes"] == 1
    assert stats["crop_unmatched_pastes"] == 0
    # The refinement of third is the only publication of its own new face.
    assert stats["fresh_crop_fps"] == 4
    assert probe.swapped[0]["crop_from_warmup"]
    assert probe.swapped[2]["crop_source_index"] == 1
    assert probe.swapped[2]["latency_ms"] == pytest.approx(50)
    assert probe.swapped[2]["crop_capture_to_pasted_ms"] == pytest.approx(240)
    assert probe.swapped[3]["crop_return_to_pasted_ms"] == pytest.approx(210)


def test_async_preview_counts_only_its_own_paste_and_mesh() -> None:
    cap = ReplayCapture([np.zeros((2, 2, 3), np.uint8)], fps=30)
    cap.start_recording(0)
    _, raw = cap.read()
    cap.release()
    probe = RunObserver(cap, 1)
    keys = iter(range(10))
    pixmap = SimpleNamespace(cacheKey=lambda: next(keys), isNull=lambda: False)
    stages = iter(("pasted", "held"))

    def compose(*args):
        stage = next(stages)
        return (raw.copy(), "", stage == "pasted"), {"compositor_state": stage, "seq_gap": 0}

    dlg = SimpleNamespace(
        _publish_live_detection=None, _present_live_frame_impl=lambda *_: None,
        _live_swap_ready=False, lbl_live=SimpleNamespace(pixmap=lambda: pixmap),
        _live_model_process=SimpleNamespace(swap=None), _compose_live_frame=compose,
    )
    probe.attach(dlg)
    comp = SimpleNamespace(_last_pts=np.tile(np.float32((3, 4)), (5, 1)))
    det = ((0, 0, 2, 2), 1.0, np.zeros((5, 2), np.float32))
    first, _ = dlg._compose_live_frame(comp, 1, raw, det, np.zeros((478, 2)), True, 1)
    comp._last_pts.fill(0)
    held, _ = dlg._compose_live_frame(comp, 1, raw, None, None, False, 1)
    dlg._present_live_frame_impl(raw, first, 0, None)
    assert probe.swapped[0]["stage"] == "pasted" and probe.swapped[0]["exact_mesh"]
    assert probe.swapped[0]["placement_drift_px"] == 5.0
    probe.swapped.clear()
    dlg._live_swap_ready = True
    dlg._present_live_frame_impl(raw, held, 0, None)
    assert not probe.swapped
    dlg._live_model_failure = "offline"
    dlg._present_live_frame_impl(raw, first, 0, None)
    assert not probe.swapped


def test_crop_clock_excludes_unknown_and_impossible_sources() -> None:
    cap = ReplayCapture([], fps=30)
    probe = RunObserver(cap, 1)
    probe.swapped = {
        i: {"published_at": 10, "crop_source_serial": serial}
        for i, serial in enumerate([None, 9, 10, 11])
    }
    probe._crop_times = {9: None, 10: (1, 9.9, 10.01)}
    stats = probe.crop_clock()
    assert stats["crop_unmatched_pastes"] == 4
    assert stats["crop_capture_to_pasted_ms"]["p95"] is None
    assert stats["fresh_crop_fps"] is None
