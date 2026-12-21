"""The live camera and a reprojected 3D observation must use the same pixels."""

import numpy as np
import pytest

from imageguard.evaluation.face_3dmm import (
    FaceObservation3D,
    euler_deg_to_rotation,
    metric_vertices_from_pose,
)
from imageguard.evaluation.live_metric_pose import matched_pose, metric_pose_enabled
from imageguard.evaluation.live_swap_process import (
    LiveSwapProcess,
    _LiveModels,
    _LiveTransport,
)
from imageguard.evaluation.neural_swap import _generator_template
from imageguard.evaluation.realtime_swap import frame_gate


@pytest.mark.parametrize("yaw", [-42, 0, 32])
def test_pose_projection_stays_on_the_original_pixel_ray(yaw):
    transform = np.eye(4)
    transform[:3, :3] = euler_deg_to_rotation(12, yaw, -7)
    transform[:3, 3] = [5, 3, -55]
    pixels = np.array([[650, 307], [803, 340], [710, 422], [690, 500], [778, 510]])
    relative_z = np.array([0.03, -0.02, -0.075, 0.02, 0.04])
    vertices = metric_vertices_from_pose(pixels, relative_z, transform, (720, 1280))
    assert vertices is not None
    projected = [640, 360] + vertices[:, :2] * [1280, -1280] / -vertices[:, 2:]
    np.testing.assert_allclose(projected, pixels, atol=1e-6)


def _sample():
    points = np.float32([[570, 294], [705, 299], [718, 369], [612, 429], [707, 422]])
    transform = np.eye(4)
    transform[:3, :3] = euler_deg_to_rotation(4, 32, 1)
    transform[2, 3] = -55
    anchors = metric_vertices_from_pose(
        points, np.array([-0.02, 0.025, -0.065, 0.006, 0.02]), transform, (720, 1280),
    )
    mesh = np.zeros((478, 2), np.float32) + [640, 360]
    mesh[[33, 133, 362, 263, 1, 61, 291]] = points[[0, 0, 1, 1, 2, 3, 4]]
    obs = FaceObservation3D.from_matrix(transform, anchors=anchors, landmarks_2d=mesh)
    return obs, mesh, ((490, 180, 300, 340), 0.99, points)


def test_matched_observation_and_metric_crop_cannot_follow_stale_pixels(monkeypatch):
    monkeypatch.delenv("IMAGEGUARD_LIVE_3D_PIPELINE", raising=False)
    assert not metric_pose_enabled()
    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v2")
    assert metric_pose_enabled()
    obs, mesh, (_, _, points) = _sample()
    assert matched_pose(obs, mesh + 1) is None
    assert matched_pose(None, mesh) is None
    pose = matched_pose(obs, mesh)
    assert pose.gate_yaw == pytest.approx(-32)
    template = _generator_template("hyperswap", 1)
    assert pose.crop(points + 10, template, 256, (720, 1280)) is None
    obs.anchors[:] = np.nan
    assert matched_pose(obs, mesh) is None
    # A new tracker publication must not mutate a pending packet.
    matrix, error = pose.crop(points, template, 256, (720, 1280))
    assert np.linalg.det(matrix[:, :2]) > 0 and error < 1e-5


def test_metric_gap_rejects_stale_pose_before_legacy_gate_or_tracking(monkeypatch):
    from imageguard.evaluation import realtime_swap
    from tests.test_realtime_swap import _build_synth_swapper

    obs, mesh, (box, score, points) = _sample()
    swapper = _build_synth_swapper(points, box)
    frame = np.zeros((720, 1280, 3), np.uint8)
    pose = matched_pose(obs, mesh)
    gate = realtime_swap.frame_gate
    angles = []

    def record(*args, **kwargs):
        angles.append(kwargs.get("metric_yaw_deg"))
        return gate(*args, **kwargs)

    monkeypatch.setattr(realtime_swap, "frame_gate", record)
    crop, meta = swapper.swap(
        frame, crop_only=True, mesh_landmarks=mesh, metric_pose=pose,
        face_detection=(box, score, points + 10),
    )
    assert crop is None and meta["gate_reason"] == "invalid_metric_pose"
    assert not angles and swapper._filter._x_prev is None and swapper._prev_pts is None
    # The same pose belongs to the next, correctly paired observation.
    monkeypatch.setattr(realtime_swap, "_hyper_session", lambda: None)
    monkeypatch.setattr(realtime_swap, "_run_hyperswap", lambda _, __, a: (a, np.ones(a.shape[:2], np.float32)))
    swapper._generated_mesh_unavailable = True
    crop, meta = swapper.swap(
        frame, crop_only=True, mesh_landmarks=mesh, metric_pose=pose,
        face_detection=(box, score, points),
    )
    assert crop is not None and meta["alignment_method"] == "3d_metric"
    assert angles == [pytest.approx(-32)]


def test_metric_yaw_replaces_only_the_legacy_angle_gate():
    obs, mesh, (box, _, points) = _sample()
    assert frame_gate(points, box)[3] == "yaw"
    pose = matched_pose(obs, mesh)
    assert frame_gate(points, box, metric_yaw_deg=pose.gate_yaw)[0]
    assert frame_gate(points, box, metric_yaw_deg=61)[3] == "yaw"
    assert frame_gate(points, box, metric_yaw_deg=np.nan)[3] == "yaw"
    assert frame_gate(points, box, np.zeros((340, 300)), metric_yaw_deg=-32)[3] == "occlusion"
    assert frame_gate(points, (0, 0, 40, 40), metric_yaw_deg=-32)[3] == "small_face"
    assert frame_gate(points * 0, box, metric_yaw_deg=-32)[3] == "degenerate"


def test_donor_preprocessing_cannot_reuse_the_other_pipelines_embedding(tmp_path, monkeypatch):
    from imageguard.evaluation import neural_swap
    from imageguard.evaluation.live_metric_pose import donor_neutralization_enabled

    donor = tmp_path / "synthetic.bin"
    with donor.open("xb") as stream:
        stream.write(b"test")
    monkeypatch.setattr(neural_swap, "ARCFACE_PATH", donor)
    monkeypatch.delenv("IMAGEGUARD_LIVE_NEUTRALIZE_DONOR", raising=False)
    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v1")
    assert not donor_neutralization_enabled()
    key = neural_swap._donor_cache_key(donor, "hyperswap")
    assert key
    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v2")
    assert donor_neutralization_enabled()
    assert neural_swap._donor_cache_key(donor, "hyperswap") != key
    monkeypatch.setenv("IMAGEGUARD_LIVE_NEUTRALIZE_DONOR", "0")
    assert neural_swap._donor_cache_key(donor, "hyperswap") == key


@pytest.mark.parametrize("reason,expected", [("liveportrait_unavailable", False), ("already_closed", True)])
def test_donor_cache_ignores_failed_neutralization(tmp_path, monkeypatch, reason, expected):
    from types import SimpleNamespace

    from imageguard.evaluation import (
        expression_sync,
        live_swap_process,
        neural_swap,
        realtime_swap,
    )

    donor = tmp_path / "sample.bin"
    with donor.open("xb") as stream:
        stream.write(b"test")
    saved = []
    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v2")
    monkeypatch.setenv("IMAGEGUARD_LIVE_NEUTRALIZE_DONOR", "1")
    monkeypatch.setenv("IMAGEGUARD_LIVE_EMBEDDING_ONLY", "1")
    monkeypatch.setattr(realtime_swap, "hyperswap_available", lambda: True)
    monkeypatch.setattr(live_swap_process, "_read_donor", lambda _: np.ones((96, 96, 3), np.uint8))
    monkeypatch.setattr(neural_swap, "load_cached_donor_embedding", lambda *_: None)
    monkeypatch.setattr(neural_swap, "save_cached_donor_embedding", lambda *args: saved.append(args))
    monkeypatch.setattr(
        expression_sync, "neutralize_donor_mouth_liveportrait",
        lambda src: (src, {"neutralized": False, "reason": reason}),
    )
    monkeypatch.setattr(
        realtime_swap, "NeuralFaceSwapper",
        lambda **kwargs: SimpleNamespace(source_identity=lambda _: (np.ones((1, 512), np.float32), None)),
    )
    models = _LiveModels()
    monkeypatch.setattr(models, "_start_kernel_prefetch", lambda: None)
    monkeypatch.setattr(models, "_ensure_generated_mesh", lambda: None)
    try:
        models.prepare_realtime(donor, "hyperswap", False)
        assert bool(saved) is expected
    finally:
        models.close()


@pytest.mark.parametrize("compact", [True, False])
def test_pose_transport_in_both_live_requests(compact):
    import pickle
    from types import SimpleNamespace

    obs, mesh, det = _sample()
    client = LiveSwapProcess()
    client._transport = _LiveTransport(compact_frame_request=compact)
    child = _LiveModels()
    child._fast = SimpleNamespace(swap=lambda frame, **kw: (None, kw))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    def dispatch(name, *args):
        assert name == ("swap_realtime_roi" if compact else "swap_realtime")
        return getattr(child, name)(*pickle.loads(pickle.dumps(args)))

    client._call = dispatch
    pose = matched_pose(obs, mesh)
    _, result = client.swap(frame, crop_only=True, mesh_landmarks=mesh, face_detection=det, metric_pose=pose)
    np.testing.assert_allclose(result["metric_pose"].anchors, pose.anchors)
    _, fallback = client.swap(frame, crop_only=True, face_detection=det, metric_pose=pose)
    assert fallback.get("metric_pose") is None


def test_turn_and_roll_never_read_previous_roi_pixels():
    import cv2

    from imageguard.evaluation.live_metric_pose import LiveMetricPose

    frame = np.full((720, 1280, 3), 203, np.uint8)
    points = np.float32([[637.25, 273.47], [711.13, 320.98], [640.29, 359.50],
                         [570.92, 405.60], [636.08, 437.87]])
    mat = np.eye(4)
    mat[:3, :3] = euler_deg_to_rotation(0, 45, -30)
    mat[2, 3] = -55.0
    rel_z = np.array([-.03443694, .03399817, -.00000187, -.02811590, .02855653])
    anchors = metric_vertices_from_pose(points, rel_z, mat, frame.shape[:2])
    pose = LiveMetricPose(mat[:3, :3], mat[:3, 3], anchors)
    matrix, _ = pose.crop(points, _generator_template("hyperswap", 1), 256, frame.shape)
    client = LiveSwapProcess()
    client._transport = _LiveTransport(compact_frame_request=True)
    child = _LiveModels()
    child._roi_canvas = np.full_like(frame, 17)

    def render(canvas, *_args):
        return cv2.warpAffine(canvas, matrix, (256, 256), flags=cv2.INTER_CUBIC)

    child.swap_realtime = render
    client._call = lambda method, *args: getattr(child, method)(*args)
    result = client.swap(
        frame, crop_only=True, face_detection=((512, 222, 255, 275), 0.99, points),
        mesh_landmarks=np.repeat(points[:1], 478, axis=0), metric_pose=pose,
    )
    np.testing.assert_array_equal(result, render(frame))


def test_cold_model_load_has_a_separate_budget_from_frame_processing(monkeypatch):
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cuda")
    client = LiveSwapProcess()
    assert client._request_timeout_s("prepare_realtime") == 45.0
    assert client._request_timeout_s("prepare_full") == 45.0
    assert client._request_timeout_s("swap_realtime_roi") == 15.0
    assert client._request_timeout_s("swap_realtime") == 15.0
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "tensorrt")
    assert LiveSwapProcess()._request_timeout_s("prepare_realtime") == 600.0


@pytest.mark.parametrize(("provider", "startup"), [("cuda", 45.0), ("auto", 45.0), ("cpu", 15.0)])
@pytest.mark.parametrize("weights_only", [True, False])
def test_cold_prefetch_deadline_is_scoped_to_loading(monkeypatch, provider, startup, weights_only):
    from types import SimpleNamespace

    from imageguard.evaluation import live_swap_process as live

    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", provider)
    client = LiveSwapProcess()
    clock = [100.0]
    deadlines = []
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(client, "_start", lambda: object())

    def reply(conn, name, args):
        deadlines.append((name, client._deadline - clock[0]))
        # Use an exact half second so subtraction preserves the next deadline.
        clock[0] += 18.5 if name == "warmup_hyperswap" and provider != "cpu" else 0.5
        return True, None

    monkeypatch.setattr(client, "_send_request_roundtrip", reply)
    client._call("warmup_hyperswap", weights_only)
    assert client._deadline is None
    client._call("swap_realtime_roi")
    assert deadlines == [("warmup_hyperswap", startup), ("swap_realtime_roi", 15.0)]
    assert client._deadline is None


def test_low_alpha_reports_real_holes_and_excludes_glasses():
    from imageguard.evaluation.face_mesh import BROW_CONTOURS
    from imageguard.evaluation.tracker_compositor import _organ_alpha_ratio

    mesh = np.zeros((478, 2), np.float32)
    mask = np.ones((20, 30), np.float32)
    assert _organ_alpha_ratio(mask, mesh, 10, 20, None) is None
    mesh[list(BROW_CONTOURS[0][:4])] = ((13, 23), (22, 23), (22, 32), (13, 32))
    mask[3:8, 3:13] = 0
    assert _organ_alpha_ratio(mask, mesh, 10, 20, None) == pytest.approx(0.5)
    assert _organ_alpha_ratio(mask, mesh, 10, 20, 1 - mask) == 0


@pytest.mark.parametrize("async_fit", ["0", "1"])
def test_expression_step_consumes_both_generated_fit_paths(monkeypatch, async_fit):
    import threading

    from imageguard.evaluation import expression_sync, realtime_swap
    from tests.test_realtime_swap import (
        _build_synth_swapper,
        _stub_no_semantics,
        _tpl_pts5,
    )

    _stub_no_semantics(monkeypatch)
    monkeypatch.setenv("IMAGEGUARD_LIVE_FIT_ASYNC", async_fit)
    monkeypatch.setattr(realtime_swap, "_hyper_session", lambda: None)
    monkeypatch.setattr(
        realtime_swap, "_run_hyperswap",
        lambda _s, _e, aligned: (aligned.copy(), np.ones(aligned.shape[:2], np.float32)),
    )
    points = _tpl_pts5(160.0, 130.0, 0.9)
    box = (100, 60, 120, 130)
    sw = _build_synth_swapper(points, box)
    mesh = np.ones((478, 2), np.float32)
    sw._organ_sync = True
    sw._gaze_state = {"old": True}
    sw._compact_gate = True
    projected = threading.Event()
    overlap = []
    project = sw._composite

    def projection(*args, **kwargs):
        result = project(*args, **kwargs)
        projected.set()
        return result

    def generated_fit(*_):
        if async_fit == "1":
            overlap.append(projected.wait(timeout=2.0))
        return None, None, None, mesh

    sw._composite = projection
    sw._fit_current_crop = generated_fit
    calls = []
    measured = []

    def fit(shape, source, _target):
        measured.append(source.copy())
        return np.zeros((*shape, 2), np.float32)

    monkeypatch.setattr(realtime_swap, "generated_face_offsets", fit)

    def sync(image, *args, **kwargs):
        calls.append(kwargs)
        points = kwargs.get("landmarks", kwargs.get("swapped_landmarks"))
        return np.full_like(image, 30 * len(calls)), {
            "applied": True, "output_landmarks": points + 1,
            "mask": np.ones(image.shape[:2], np.float32),
        }

    monkeypatch.setattr(expression_sync, "sync_eyelid_and_gaze_3d", sync)
    monkeypatch.setattr(expression_sync, "sync_mouth_expression_gated", sync)
    rendered, meta = sw.swap(
        np.zeros((240, 320, 3), np.uint8), crop_only=True,
        mesh_landmarks=mesh, face_detection=(box, 0.95, points),
    )
    assert overlap == ([True] if async_fit == "1" else [])
    assert rendered is meta["face_crop"] and (rendered == 60).all()
    assert len(calls) == 2 and calls[1]["zero_cutout_mode"]
    assert calls[0]["track_target_gaze"] is True
    assert calls[0]["live_eye_crop"] is True
    assert all(call["include_maps"] is False for call in calls)
    for key in ("generated_fit_ms", "fit_wait_ms", "organ_sync_ms", "surface_fit_ms"):
        assert 0.0 <= meta[key] <= meta["ms"]
    assert meta["organ_sync"]["applied"]
    assert meta["organ_sync"]["eyes"] == meta["organ_sync"]["mouth"] == {"applied": True}
    np.testing.assert_array_equal(calls[1]["swapped_landmarks"], mesh + 1)
    np.testing.assert_array_equal(meta["generated_mesh"], mesh + 2)
    assert len(measured) == 1
    np.testing.assert_array_equal(measured[0], mesh + 2)
    sw.reset()
    assert sw._gaze_state == {}


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.uint8])
@pytest.mark.parametrize("full", [True, False])
def test_prepared_gate_count_keeps_float32_threshold_and_strides(dtype, full):
    _, _, (box, _, points) = _sample()
    x, y, w, h = box
    shape = (720, 1280) if full else (h, w + 8)
    mask = np.random.default_rng(314).integers(0, 2, (*shape, 2)).astype(dtype)
    patch = mask[y:y + h, x:x + w, 0] if full else mask[:, :w, 0]
    if dtype != np.uint8:
        patch[:, :5] = [0.5, 0.500000001, np.nan, np.inf, -np.inf]
    expected = 1.0 - float(np.mean(patch.astype(np.float32) > 0.5))
    mask.flags.writeable = False
    _, _, actual, _ = frame_gate(points, box, mask if full else mask[:, :w], metric_yaw_deg=0)
    assert actual == expected


@pytest.mark.parametrize("async_fit", ["0", "1"])
def test_generated_clock_tracks_capture_intervals_despite_worker_jitter(monkeypatch, async_fit):
    from types import SimpleNamespace

    from imageguard.evaluation import realtime_swap as rt
    from tests.test_realtime_swap import _build_synth_swapper, _stub_no_semantics

    _stub_no_semantics(monkeypatch)
    monkeypatch.setenv("IMAGEGUARD_LIVE_FIT_ASYNC", async_fit)
    monkeypatch.setenv("IMAGEGUARD_LIVE_FAST_CROP_MESH", "1")
    monkeypatch.setattr(rt, "_hyper_session", lambda: None)
    monkeypatch.setattr(rt, "_run_hyperswap", lambda _s, _e, aligned: (
        aligned.copy(), np.ones(aligned.shape[:2], np.float32),
    ))
    obs, mesh, det = _sample()
    sw = _build_synth_swapper(det[2], det[0])
    frame = np.zeros((720, 1280, 3), np.uint8)
    times = []
    wall = [70000]
    monkeypatch.setattr(rt, "time", SimpleNamespace(
        perf_counter=rt.time.perf_counter, monotonic_ns=lambda: wall[0] * 1_000_000,
    ))

    def detect(img, *, timestamp_ms):
        times.append(timestamp_ms)
        return None, mesh

    sw._generated_mesh_video = SimpleNamespace(detect=detect, close=lambda: None)
    monkeypatch.setattr(rt, "_fit_crop_offsets", lambda *_: None)
    try:
        for stamp, elapsed in [
            (3.0, 40), (3.1, 176), (3.2, 24), (3.267, 98),
            (None, 63), (float("nan"), 42), (2.0, 60), (2.08, 11), (2.01, 23),
        ]:
            wall[0] += elapsed
            crop, _ = sw.swap(
                frame, crop_only=True, face_detection=det, mesh_landmarks=mesh,
                metric_pose=matched_pose(obs, mesh), captured_at=stamp,
            )
            assert crop is not None
        np.testing.assert_array_equal(np.diff(times), [100, 100, 67, 63, 42, 60, 80, 23])
    finally:
        sw.close()


def test_prepared_gate_uses_only_pending_metric_fit(monkeypatch):
    import threading

    from imageguard.evaluation import realtime_swap as rt
    from tests.test_realtime_swap import _build_synth_swapper, _stub_no_semantics

    _stub_no_semantics(monkeypatch)
    monkeypatch.setenv("IMAGEGUARD_LIVE_FIT_ASYNC", "1")
    monkeypatch.setattr(rt, "_hyper_session", lambda: None)
    monkeypatch.setattr(rt, "_run_hyperswap", lambda _s, _e, aligned: (
        aligned.copy(), np.ones(aligned.shape[:2], np.float32),
    ))
    obs, mesh, (box, score, points) = _sample()
    sw = _build_synth_swapper(points, box)
    sw._compact_gate = True
    ready = threading.Event()
    overlap = []
    sample = rt._ProjectedGateMask.sample

    def observe(self, *args):
        result = sample(self, *args)
        ready.set()
        return result

    def fit(*args):
        overlap.append(ready.wait(timeout=2.0))
        return None, None, None, None

    sw._fit_current_crop = fit
    monkeypatch.setattr(rt._ProjectedGateMask, "sample", observe)
    frame = np.zeros((720, 1280, 3), np.uint8)
    crop, _ = sw.swap(
        frame, crop_only=True, mesh_landmarks=mesh, metric_pose=matched_pose(obs, mesh),
        face_detection=(box, score, points),
    )
    assert crop is not None and overlap == [True]
    gate = sw._prev_mask_full
    assert gate.prepared is not None
    monkeypatch.setenv("IMAGEGUARD_LIVE_FIT_ASYNC", "0")
    crop, _ = sw.swap(
        frame, crop_only=True, mesh_landmarks=mesh, metric_pose=matched_pose(obs, mesh),
        face_detection=(box, score, points),
    )
    assert crop is not None and sw._prev_mask_full.prepared is None
    sw.reset()
    assert sw._prev_mask_full is None


@pytest.mark.parametrize("origin", [(43, 35), (-12, 4), (251, 203)])
def test_prepared_gate_matches_uncached_region_and_rechecks_misses(monkeypatch, origin):
    from imageguard.evaluation import realtime_swap as rt

    pixels = np.random.default_rng(29).random((317, 395), dtype=np.float32) * 0.01
    pixels[:, 60:350] += 0.98
    gate = rt._ProjectedGateMask(pixels, 29, 17, 3.9)
    x, y = origin
    prepared = gate.prepare((x, y, 185, 172))
    assert prepared.prepared is not None
    cached = prepared.prepared[2]
    for dx, w, h, hit in [(0, 185, 172, True), (0, 192, 170, True), (1, 184, 172, False),
                          (0, 222, 177, False), (0, 180, 213, False)]:
        expected = gate.sample(x + dx, y, w, h)
        actual = prepared.sample(x + dx, y, w, h)
        assert np.shares_memory(actual, cached) == hit
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)
        np.testing.assert_array_equal(actual > 0.5, expected > 0.5)
    near = rt._ProjectedGateMask(np.full_like(pixels, 0.5), 29, 17, 3.9)
    assert near.prepare((x, y, 185, 172)) is near
    monkeypatch.setattr(rt._ProjectedGateMask, "sample", lambda *_: pytest.fail("oversized"))
    assert gate.prepare((x, y, 100000, 172)) is gate


@pytest.mark.parametrize("fit_available", [True, False])
def test_metric_gaze_keeps_eye_pixels_and_landmarks_until_uv_lookup(monkeypatch, fit_available):
    from imageguard.evaluation import expression_sync, realtime_swap
    from tests.test_realtime_swap import _build_synth_swapper, _stub_no_semantics
    from tests.test_zero_cutout_organ_sync import _synth_pts478

    _stub_no_semantics(monkeypatch)
    monkeypatch.setenv("IMAGEGUARD_LIVE_FIT_ASYNC", "0")
    monkeypatch.setattr(realtime_swap, "_hyper_session", lambda: None)
    monkeypatch.setattr(
        realtime_swap, "_run_hyperswap",
        lambda _s, _e, aligned: (aligned.copy(), np.ones(aligned.shape[:2], np.float32)),
    )
    obs, mesh, (box, score, points) = _sample()
    sw = _build_synth_swapper(points, box)
    sw._organ_sync = sw._compact_gate = True
    sw._gaze_state = {"gaze": np.float32([[2.0, 0], [-2.0, 0]])}
    source = _synth_pts478()
    captured = {}

    def record_raw(image, *_):
        captured["raw"] = image.copy()
        return None, None, None, source

    def fit(shape, measured, target):
        captured["fit"] = measured.copy()
        captured["target"] = target.copy()
        return np.zeros((*shape, 2), np.float32) if fit_available else None

    def lips(image, *_args, swapped_landmarks, **_kwargs):
        np.testing.assert_array_equal(image, captured["raw"])
        np.testing.assert_array_equal(swapped_landmarks, source)
        edited = image.copy()
        edited[175:180, 115:140] = 206
        return edited, {"applied": True, "output_landmarks": swapped_landmarks}

    sw._fit_current_crop = record_raw
    monkeypatch.setattr(realtime_swap, "generated_face_offsets", fit)
    monkeypatch.setattr(expression_sync, "sync_mouth_expression_gated", lips)
    monkeypatch.setattr(
        expression_sync, "sync_eyelid_and_gaze_3d",
        lambda *_a, **_kw: pytest.fail("a reusable metric crop must not bake in an old blink"),
    )
    rendered, meta = sw.swap(
        np.zeros((720, 1280, 3), np.uint8), crop_only=True,
        mesh_landmarks=mesh, metric_pose=matched_pose(obs, mesh),
        face_detection=(box, score, points),
    )
    assert rendered is not None and meta["alignment_method"] == "3d_metric"
    assert sw._gaze_state == {}
    assert meta["organ_sync"]["eyes"] == {
        "applied": False, "reason": "deferred_to_uv" if fit_available else "no_surface_fit",
    }
    assert meta["organ_sync"]["mouth"]["applied"]
    np.testing.assert_array_equal(rendered[:140], captured["raw"][:140])
    assert (rendered[175:180, 115:140] == 206).all()
    np.testing.assert_array_equal(captured["fit"], source)
    assert captured["target"].shape == (478, 2)
    np.testing.assert_array_equal(meta["generated_mesh"], source)
    if fit_available:
        np.testing.assert_array_equal(meta["crop_fit_offsets"], np.zeros((256, 256, 2), np.float32))
    else:
        assert "crop_fit_offsets" not in meta


@pytest.mark.parametrize("gap", ["missing", "failed", "long", "reversed"])
def test_live_gaze_never_carries_motion_across_a_gap(monkeypatch, gap):
    from imageguard.evaluation import expression_sync, realtime_swap
    from tests.test_realtime_swap import (
        _build_synth_swapper,
        _stub_no_semantics,
        _tpl_pts5,
    )
    from tests.test_zero_cutout_organ_sync import _synth_pts478

    _stub_no_semantics(monkeypatch)
    monkeypatch.setenv("IMAGEGUARD_LIVE_FIT_ASYNC", "0")
    monkeypatch.setattr(realtime_swap, "_hyper_session", lambda: None)
    monkeypatch.setattr(
        realtime_swap, "_run_hyperswap",
        lambda _s, _e, aligned: (aligned.copy(), np.ones(aligned.shape[:2], np.float32)),
    )
    points = _tpl_pts5(160.0, 130.0, 0.9)
    box = (100, 60, 120, 130)
    sw = _build_synth_swapper(points, box)
    sw._organ_sync = sw._compact_gate = True
    sw._gaze_state = {}
    target = _synth_pts478()
    source = target.copy()
    source[468, 0] -= 4
    failure = False
    sw._fit_current_crop = lambda *_: None if failure else (None, None, None, source)
    monkeypatch.setattr(
        realtime_swap, "generated_face_offsets",
        lambda shape, *_: np.zeros((*shape, 2), np.float32),
    )
    real = expression_sync.sync_eyelid_and_gaze_3d
    shifts = []

    def measure(image, **kwargs):
        kwargs["target_landmarks"] = target
        result, meta = real(image, **kwargs)
        shifts.append(meta["eyes"]["left"]["gaze_applied"][0])
        return result, meta

    monkeypatch.setattr(expression_sync, "sync_eyelid_and_gaze_3d", measure)

    def swap(mesh):
        out, _ = sw.swap(
            np.zeros((240, 320, 3), np.uint8), crop_only=True,
            mesh_landmarks=mesh, face_detection=(box, 0.95, points),
        )
        assert out is not None

    swap(target)
    assert shifts[-1] > 0
    if gap in ("missing", "failed"):
        failure = gap == "failed"
        swap(target if failure else None)
        failure = False
        assert "gaze" not in sw._gaze_state
    elif gap == "long":
        sw._last_filter_ts -= 1.0
    reverse = gap in ("reversed", "failed")
    source[468, 0] = target[468, 0] + (3.0 if reverse else -3.0)
    swap(target)
    # 3 pixels minus the final compositor's 7.5% of a 28-pixel eye.
    assert shifts[-1] == pytest.approx(-0.9 if reverse else 0.9, abs=0.001)
    assert shifts[-1] == pytest.approx(sw._gaze_state["gaze"][0, 0], abs=0.001)


def test_updated_landmarks_follow_the_iris_and_lip_warps():
    from imageguard.evaluation import expression_sync
    from imageguard.evaluation.face_mesh import INNER_LIP_CONTOUR
    from tests.test_zero_cutout_organ_sync import _synth_pts478

    image = np.full((256, 256, 3), 128, np.uint8)
    mesh = _synth_pts478(mouth_open=0.4)
    original = mesh.copy()
    eye_frame, eyes = expression_sync.sync_eyelid_and_gaze_3d(
        image, landmarks=mesh, target_ear=(0.18, 0.28), gaze_delta=(1.5, 1.0),
    )
    shifted = eyes["output_landmarks"]
    np.testing.assert_allclose(shifted[468] - mesh[468], [1.5, 1.0], atol=0.05)
    _, lips = expression_sync.sync_mouth_expression_gated(
        eye_frame, image, None, target_landmarks=_synth_pts478(mouth_open=0.02),
        swapped_landmarks=shifted, zero_cutout_mode=True,
    )
    after = lips["output_landmarks"]
    contour = list(INNER_LIP_CONTOUR)
    assert np.ptp(after[contour, 1]) < np.ptp(mesh[contour, 1])
    np.testing.assert_allclose(after[468], shifted[468])
    np.testing.assert_array_equal(mesh, original)


def test_current_pose_is_consumed_before_waiting_for_next_camera_frame(qtbot, tmp_path, monkeypatch):
    import time

    from imageguard.ui.app import build_services
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _: None)
    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v2")
    analysis, _ = build_services(db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art")
    dlg = LiveDemoStudioDialog(analysis)
    qtbot.addWidget(dlg)
    dlg.chk_live_swap.setChecked(True)
    dlg.chk_live_fast.setChecked(True)
    dlg._live_effective_engine = "neural"
    dlg._live_running.set()
    dlg._live_timer.start(60_000)
    frame = np.zeros((720, 1280, 3), np.uint8)
    dlg._live_neural_result = frame
    submitted = []
    monkeypatch.setattr(dlg, "_prepare_live_compositor", lambda *_: (object(), ""))
    monkeypatch.setattr(dlg, "_submit_live_render", lambda *a, **kw: submitted.append(a[4:6]))
    obs, mesh, det = _sample()
    now = time.perf_counter()
    dlg._cam_latest_frame, dlg._cam_frame_seq, dlg._cam_latest_at = frame.copy(), 4, now
    dlg._det_active_seq, dlg._det_active_started = 4, now
    dlg._det_last_track_frame_ms = 25
    dlg._publish_live_detection(
        dlg._live_open_gen, 3, frame, det, mesh, captured_at=now - 0.033,
        metric_pose=matched_pose(obs, mesh),
    )
    dlg._on_live_tick()
    assert submitted == [(True, 3)]
    dlg._publish_live_detection(dlg._live_open_gen, 4, frame, det, None, captured_at=now)
    assert dlg._live_metric_pose is None
    dlg.close()


def test_live_metric_pose_rejects_nonfinite_and_degenerate_pose_inputs():
    from imageguard.evaluation.live_metric_pose import LiveMetricPose

    def fresh():
        obs, mesh, (_, _, points) = _sample()
        pose = matched_pose(obs, mesh)
        assert pose is not None
        return obs, mesh, points, pose

    # Copy safety in both directions.
    obs, mesh, points, pose = fresh()
    original = (pose.rotation.copy(), pose.translation.copy(), pose.anchors.copy())
    obs.rotation[:] = 0.0
    obs.translation[:] = 0.0
    obs.anchors[:] = 0.0
    np.testing.assert_array_equal(pose.rotation, original[0])
    np.testing.assert_array_equal(pose.translation, original[1])
    np.testing.assert_array_equal(pose.anchors, original[2])

    obs, mesh, points, pose = fresh()
    obs_rotation = obs.rotation.copy()
    pose.rotation[:] = 0.0
    pose.translation[:] = 0.0
    pose.anchors[:] = 0.0
    np.testing.assert_array_equal(obs.rotation, obs_rotation)
    assert matched_pose(obs, mesh) is not None

    # Non-finite pose fields must be rejected instead of surviving into a crop.
    obs, mesh, _, _ = fresh()
    obs.rotation[0, 0] = np.nan
    assert matched_pose(obs, mesh) is None
    obs, mesh, _, _ = fresh()
    obs.translation[2] = np.nan
    assert matched_pose(obs, mesh) is None

    # Degenerate anchor/translation/depth states are rejected.
    for mutate in (
        lambda o: o.anchors.__setitem__((2, 2), 0.0),
        lambda o: o.anchors.__setitem__((2, 2), 1.0),
        lambda o: o.translation.__setitem__(2, 0.0),
        lambda o: o.translation.__setitem__(2, 5.0),
        lambda o: setattr(o, "anchors", o.anchors[:4]),
        lambda o: setattr(o, "rotation", euler_deg_to_rotation(0.0, 90.0, 0.0)),
    ):
        obs, mesh, _, _ = fresh()
        mutate(obs)
        assert matched_pose(obs, mesh) is None

    # gate_yaw flips the camera-pose yaw sign and ignores roll/pitch.
    for yaw in (-45.0, -20.0, 0.0, 25.0, 45.0):
        candidate = LiveMetricPose(
            euler_deg_to_rotation(15.0, yaw, -25.0),
            np.array((0.0, 0.0, -1.0)),
            np.ones((5, 3)),
        )
        assert candidate.gate_yaw == pytest.approx(-yaw, abs=1e-9)

    # Malformed points/frames are rejected by crop rather than raising.
    obs, mesh, points, pose = fresh()
    template = _generator_template("hyperswap", 1)
    for bad_points in (
        np.full((5, 2), np.nan),
        np.zeros((5, 3)),
        points[:4].copy(),
        None,
    ):
        assert pose.crop(bad_points, template, 256, (720, 1280)) is None
    for bad_shape in ((0, 0), (720, 0), (720,)):
        assert pose.crop(points, template, 256, bad_shape) is None


def test_metric_crop_uses_full_frame_intrinsics_and_reprojection_gate():
    from imageguard.evaluation.face_3dmm import align_face_3d_metric

    obs, mesh, (_, _, points) = _sample()
    pose = matched_pose(obs, mesh)
    assert pose is not None
    template = _generator_template("hyperswap", 1)
    matrix, error = pose.crop(points, template, 256, (720, 1280))
    expected, meta = align_face_3d_metric(
        points,
        rotation=pose.rotation,
        translation=pose.translation,
        anchors_3d=pose.anchors,
        template=template,
        output_size=256,
        focal_length=1280.0,
        principal_point=(640.0, 360.0),
    )
    assert meta["method"] == "3d_metric"
    assert meta["focal_length"] == pytest.approx(1280.0)
    assert meta["principal_point"] == pytest.approx((640.0, 360.0))
    np.testing.assert_allclose(matrix, expected, atol=1e-6)
    assert error == pytest.approx(meta["reprojection_error_px"], abs=1e-9)
    assert error < 1e-5

    accepted = pose.crop(points + np.array((1.2, 0.0), np.float32), template, 256, (720, 1280))
    assert accepted is not None and 0.0 <= accepted[1] <= 2.0
    assert pose.crop(points + 2.5, template, 256, (720, 1280)) is None
