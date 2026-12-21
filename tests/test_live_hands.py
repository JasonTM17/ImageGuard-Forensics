"""Live finger occlusion, frame ownership and camera retirement."""

import threading
import time
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from imageguard.evaluation import live_hands as hands


def _open_hand() -> np.ndarray:
    points = [(150, 240)]
    for x in (50, 100, 150, 200, 250):
        points.extend((x, y) for y in (160, 125, 90, 55))
    return np.asarray(points, np.float32)


def _thumb_frame(shift):
    # A bent thumb crossing a stationary, dark line (the mouth).
    points = _open_hand() + np.float32([60, 0])
    points[1:5] = [[138, 166], [108, 142], [92 + shift / 2, 103], [86 + shift, 65]]
    image = np.full((280, 384, 3), 77, np.uint8)
    cv2.line(image, (46, 68), (134, 68), (34, 35, 60), 6)
    hull = cv2.convexHull(points[[0, 1, 2, 5, 9, 13, 17]].astype(np.int32))
    cv2.fillConvexPoly(image, hull, (155, 185, 220))
    for digit in points[1:].reshape(5, 4, 2).astype(np.int32):
        cv2.polylines(image, [digit], False, (155, 185, 220), 26)
        cv2.circle(image, digit[-1], 9, (174, 200, 240), -1)
    return image, points


def _detect_mask(frame, *groups):
    h, w = frame.shape[:2]
    landmarks = [[SimpleNamespace(x=x / w, y=y / h) for x, y in pts] for pts in groups]
    worker = hands.LiveHands()
    worker._mp = SimpleNamespace(Image=lambda **kwargs: None, ImageFormat=SimpleNamespace(SRGB=1))
    worker._engine = SimpleNamespace(
        detect_for_video=lambda *_: SimpleNamespace(hand_landmarks=landmarks)
    )
    try:
        mask, _ = worker._detect(frame)
        assert mask is not None
        return mask
    finally:
        worker.close()


@pytest.mark.parametrize("shift", [0, -23, 23])
@pytest.mark.parametrize("invert", [False, True])
def test_tip_edge_stops_at_finger_without_erasing_the_lip(shift, invert):
    previous, points = _thumb_frame(0)
    current, _ = _thumb_frame(shift)
    region = np.s_[35:95, 28:140]
    # The fixture draws the hand brighter than the mouth and the background.
    visible = current[region][..., 0] > 130
    if invert:
        previous, current = 255 - previous, 255 - current
    cached = _detect_mask(previous, points)
    hand = hands.track_cached_hand(current, cached) if shift else cached
    assert hand is not None
    alpha = np.zeros(current.shape[:2], np.float32)
    alpha[hand.area] = hand.opacity
    assert alpha[region][visible].mean() > 0.97
    assert np.abs(alpha[region] - visible).mean() < 0.035


@pytest.mark.parametrize(("shift", "blur"), [(-40, 1), (40, 1), (-28, 9), (40, 9)])
def test_fast_thumb_keeps_tip_and_releases_lip_after_motion(shift, blur):
    previous, points = _thumb_frame(0)
    current, _ = _thumb_frame(shift)
    current = cv2.blur(current, (blur, 1))
    original = current.copy()
    cached = _detect_mask(previous, points)
    joints = cached.motion.joints[0].copy()
    tracked = hands.track_cached_hand(current, cached)
    assert tracked is not None
    shown = np.zeros_like(current)
    hands.preserve_hand(current, shown, tracked)
    x = 86 + shift
    np.testing.assert_array_equal(shown[62:69, x - 3:x + 4], current[62:69, x - 3:x + 4])
    assert not shown[62:69, 83:90].any()
    np.testing.assert_array_equal(current, original)
    np.testing.assert_array_equal(cached.motion.joints[0], joints)


def test_tip_recovery_rejects_ambiguous_stationary_flat_and_clipped_patches():
    before = np.full((70, 120), 50, np.uint8)
    center, predicted = np.float32([25, 35]), np.float32([80, 35])
    cv2.circle(before, (25, 35), 5, 220, -1)
    after = np.full_like(before, 50)
    cv2.circle(after, (80, 35), 5, 220, -1)
    match = hands._match_tip_cap
    np.testing.assert_array_equal(match(before, after, center, predicted, 14), predicted)
    assert match(before, after, predicted, center, 14) is None
    assert match(before, after, np.float32([12, 35]), predicted, 14) is None
    assert match(before, np.maximum(before, after), center, predicted, 14) is None
    # Two equal peaks inside the search window provide no reliable correspondence.
    after.fill(50)
    for x in (67, 93):
        cv2.circle(after, (x, 35), 5, 220, -1)
    assert match(before, after, center, predicted, 14) is None


def test_tip_edge_keeps_geometry_without_two_visible_edges():
    frame, points = _thumb_frame(0)
    faint = np.full_like(frame, 140)
    faint[frame[..., 0] > 130] = 155
    clipped = np.roll(frame, -83, axis=1)
    for image, joints in ((faint, points), (clipped, points - [83, 0])):
        hand = _detect_mask(image, joints)
        original = hands.hand_mask(joints, image.shape[:2], hands.HandConfig())
        # The thumb is low contrast or clipped. Other digits may still be visible.
        y, x = hand.area
        right = int(joints[4, 0]) + 24 - x.start
        thumb = np.s_[:88 - y.start, :right]
        assert original.opacity[thumb].max() == 1
        np.testing.assert_array_equal(hand.opacity[thumb], original.opacity[thumb])


def test_hand_flow_is_bounded_to_original_capture_and_releases_lost_foreground():
    frame, pts = _thumb_frame(0)
    cached = _detect_mask(frame, pts)
    assert hands.track_cached_hand(frame, cached) is cached
    assert hands.track_cached_hand(frame[:-1], cached) is None
    assert hands.track_cached_hand(np.full_like(frame, 77), cached) is None
    featureless = np.full_like(frame, 165)
    still = _detect_mask(featureless, pts)
    assert hands.track_cached_hand(featureless, still) is still


def test_inconsistent_large_motion_cannot_restore_a_lost_hand(monkeypatch):
    image, pts = _thumb_frame(0)
    cached = _detect_mask(image, pts)
    # Every shift is reversible but too large to represent a tracked hand.
    def jump(_before, _after, points, _output, **_kwargs):
        end = points.copy()
        end[:, 0] = (end[:, 0] + 192) % 384
        return end, np.ones((len(end), 1), np.uint8), np.zeros((len(end), 1), np.float32)

    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", jump)
    assert hands.track_cached_hand(np.full_like(image, 77), cached) is None


def test_close_hands_track_individual_tips_in_opposite_directions():
    frame, joints = _thumb_frame(0)
    a, _ = _thumb_frame(-28)
    b, _ = _thumb_frame(28)
    before = cv2.resize(np.hstack([frame, frame]), (1536, 560))
    current = cv2.resize(np.hstack([a, b]), (1536, 560))
    mask = _detect_mask(before, joints * 2, (joints + [384, 0]) * 2)
    tracked = hands.track_cached_hand(current, mask)
    assert tracked is not None and tracked.count == 2
    out = np.zeros_like(current)
    hands.preserve_hand(current, out, tracked)
    for orig, shift in ((86, -28), (470, 28)):
        tip = (orig + shift) * 2
        np.testing.assert_array_equal(out[130, tip], current[130, tip])
        assert not out[130, orig * 2].any()


@pytest.mark.parametrize("shift", [-23, 23, None, "lost"])
def test_cached_thumb_follows_motion_and_releases_previous_lip_pixels(
    qtbot, tmp_path, monkeypatch, shift,
):
    from imageguard.ui.app import build_services
    from imageguard.ui.widgets import live_demo_dialog as studio

    monkeypatch.setattr(studio.LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _: None)
    service, *_ = build_services(db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art")
    dlg = studio.LiveDemoStudioDialog(service, out_dir=tmp_path)
    qtbot.addWidget(dlg)
    before, landmarks = _thumb_frame(0)
    current = np.full_like(before, 77) if shift == "lost" else _thumb_frame(shift or 0)[0]
    original = current.copy()
    detected = _detect_mask(before, landmarks)
    if shift is None:
        # Arrival of a late result cannot start the mask's lifetime over.
        detected = replace(detected, observed_at=time.perf_counter() - 10.0)
    dlg._live_last_hand = detected
    dlg._live_last_hand_at = detected.observed_at
    dlg._live_hands = SimpleNamespace(
        submit=lambda _: None, latest=lambda: (detected, 1), close=lambda: None,
    )
    guard = []

    def compose(*args):
        guard.append(args[-1])
        return (np.full_like(current, 125), "", True), {}

    monkeypatch.setattr(dlg, "_compose_live_frame", compose)
    presented = []
    monkeypatch.setattr(
        dlg, "_present_live_frame", lambda _, output, *_args: presented.append(output[0])
    )
    det = ((70, 50, 32, 32), 1.0, np.ones((5, 2), np.float32))
    assert studio._live_hand_blocks_model(detected, det)
    try:
        dlg._submit_live_render(object(), current, det, None, False, 2, 0, waiting_message="")
        qtbot.waitUntil(lambda: len(presented) == 1, timeout=2500)
        out = presented[0]
        if shift in (None, "lost"):
            assert guard == [False]
            assert (out == 125).all()
            if shift is None:
                assert dlg._live_last_hand is None
            assert not dlg._live_hand_covers_face
            return
        np.testing.assert_array_equal(out[65, 86 + shift], original[65, 86 + shift])
        assert (out[65, 86] == 125).all()
        np.testing.assert_array_equal(out[65, 160], original[65, 160])
        np.testing.assert_array_equal(current, original)
        assert dlg._live_last_hand is detected
    finally:
        dlg.close()


def test_live_studio_workers_auto_delete_enabled(qtbot):
    """Worker live phải auto-delete để closure không giữ frame 5 MB mỗi khung."""
    from imageguard.ui.widgets import live_demo_dialog as studio

    worker = studio._StudioWorker("x", lambda *_a, **_k: None)
    assert worker.autoDelete() is True
    vcam_worker = studio._VcamCheckWorker(
        np.zeros((4, 4, 3), np.uint8), object(), object()
    )
    assert vcam_worker.autoDelete() is True


def test_fingertips_and_palm_visible_but_not_empty_space():
    frame = np.full((280, 300, 3), 21, np.uint8)
    out = np.full_like(frame, 180)
    hand = hands.hand_mask(_open_hand(), frame.shape[:2], hands.HandConfig())
    assert hand is not None
    assert hands.preserve_hand(frame, out, hand) > 0
    assert (out[55, 100] == 21).all() and (out[180, 150] == 21).all()
    assert (out[80, 125] == 180).all() and (out[0, 0] == 180).all()
    assert (frame == 21).all()
    assert hands.preserve_hand(frame, frame, hand) == 0
    # Lòng bàn tay phải đục (alpha gần 1.0) tới mép da, không trong suốt ở viền.
    ya, xa = hand.area
    assert hand.opacity[180 - ya.start, 150 - xa.start] > 0.99
    assert hand.opacity[80 - ya.start, 125 - xa.start] == 0.0


def test_hand_overlaps_face_only_inside_bbox():
    cfg = hands.HandConfig()
    hand = hands.hand_mask(_open_hand(), (280, 300), cfg)
    assert hand is not None
    assert hands.hand_overlaps_face(hand, (40, 40, 180, 160)) is True
    assert hands.hand_overlaps_face(hand, (0, 0, 20, 20)) is False
    assert hands.hand_overlaps_face(hand, None) is False
    assert hands.hand_overlaps_face(None, (40, 40, 180, 160)) is False


def test_hand_detect_transient_error_does_not_disable_for_session() -> None:
    worker = hands.LiveHands()
    worker._disabled = False

    class _Engine:
        def detect_for_video(self, *_args, **_kwargs):
            raise RuntimeError("transient")

    worker._engine = _Engine()
    worker._mp = SimpleNamespace(
        Image=lambda **_kw: object(), ImageFormat=SimpleNamespace(SRGB=1)
    )
    try:
        result, ms = worker._detect(np.zeros((120, 160, 3), np.uint8))
        assert result is None and ms >= 0.0
        assert worker._disabled is False
    finally:
        worker._task = None
        worker._pool.shutdown(wait=False)


def test_hand_mask_handles_frame_edges_and_invalid_tracks():
    cfg = hands.HandConfig()
    shape = (100, 120)
    partial = hands.hand_mask(_open_hand() - 48, shape, cfg)
    assert partial is not None and partial.opacity.shape == shape
    for points in (_open_hand() + 500, _open_hand()[:4], np.full((21, 2), np.nan)):
        assert hands.hand_mask(points, shape, cfg) is None


def test_two_hands_preserve_finger_gaps_and_do_not_double_soft_edges():
    a = hands.HandMask(np.s_[0:3, 1:5], np.full((3, 4), 0.6, np.float32))
    b = hands.HandMask(np.s_[2:5, 4:6], np.full((3, 2), 0.4, np.float32))
    assert hands.combine_hands([]) is None and hands.combine_hands([a]) is a
    both = hands.combine_hands([a, b])
    assert both.count == 2 and both.area == np.s_[0:5, 1:6]
    assert both.opacity[2, 3] == pytest.approx(0.6)
    assert both.opacity[4, 4] == pytest.approx(0.4)
    assert both.opacity[4, 0] == 0


@pytest.mark.parametrize("present", [False, True])
def test_missing_or_corrupt_hand_model_does_not_break_preview(monkeypatch, tmp_path, present):
    path = tmp_path / "invalid.task"
    if present:
        path.write_bytes(b"invalid")
    monkeypatch.setattr(hands, "HAND_PATH", path)
    worker = hands.LiveHands(hands.HandConfig())
    frame = np.zeros((3, 4, 3), np.uint8)
    try:
        if present:
            assert worker.submit(frame).result(timeout=20)[0] is None
        assert worker.submit(frame) is None
    finally:
        worker.close()


def test_busy_worker_never_reuses_or_queues_an_earlier_frame(monkeypatch):
    started, done, closed = threading.Event(), threading.Event(), threading.Event()
    worker = hands.LiveHands()
    worker._disabled = False

    def detect(_frame):
        started.set()
        assert done.wait(3)
        return None, 1.0

    monkeypatch.setattr(worker, "_detect", detect)
    monkeypatch.setattr(worker, "_release", closed.set)
    frame = np.zeros((3, 4, 3), np.uint8)
    try:
        first = worker.submit(frame)
        assert first is not None and started.wait(2)
        assert worker.submit(frame.copy()) is None
        worker.close()
        assert worker.submit(frame) is None
    finally:
        done.set()
    assert closed.wait(2)


def test_live_hands_submit_default_pacing_all_engines(
    qapp, qtbot, monkeypatch, tmp_path
) -> None:
    from imageguard.ui.app import build_services
    from imageguard.ui.widgets import live_demo_dialog as studio

    monkeypatch.delenv("IMAGEGUARD_LIVE_HANDS_EVERY", raising=False)
    monkeypatch.setattr(
        studio.LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _: None
    )
    services = build_services(
        db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art"
    )
    dlg = studio.LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    submitted: list[object] = []
    monkeypatch.setattr(
        studio.LiveHands, "submit", lambda _, image: submitted.append(image) or None
    )
    # Cả engine không-nhanh/classical cũng phải được phủ bàn tay.
    dlg._live_mesh_requested = False
    frame = np.zeros((32, 40, 3), np.uint8)
    fake_worker = SimpleNamespace(cancelled=threading.Event())
    monkeypatch.setattr(studio, "_StudioWorker", lambda *_a, **_k: fake_worker)
    dlg._live_render_pool = SimpleNamespace(
        start=lambda _w: None, waitForDone=lambda *_: True
    )
    try:
        for seq in (1, 2, 3):
            dlg._submit_live_render(
                object(), frame, ((0, 0, 8, 8), 1.0, np.ones((5, 2), np.float32)),
                None, False, seq, 0.0, waiting_message="",
            )
        assert len(submitted) == 2  # mặc định dò khung 1,3; khung 2 dùng mask cache
        submitted.clear()
        dlg._live_hand_covers_face = True
        dlg._live_last_hand_at = time.perf_counter()
        dlg._submit_live_render(
            object(), frame, ((0, 0, 8, 8), 1.0, np.ones((5, 2), np.float32)),
            None, False, 4, 0.0, waiting_message="",
        )
        assert len(submitted) == 1  # Che mặt thì dò cả khung chẵn khi bộ dò rảnh.
        submitted.clear()
        dlg._live_hand_frame = 0
        monkeypatch.setenv("IMAGEGUARD_LIVE_HANDS_EVERY", "1")
        for seq in (4, 145):
            dlg._submit_live_render(
                object(), frame, ((0, 0, 8, 8), 1.0, np.ones((5, 2), np.float32)),
                None, False, seq, 0.0, waiting_message="",
            )
        assert len(submitted) == 2
    finally:
        dlg._live_render_job = None
        dlg.close()


@pytest.mark.parametrize("fps", [9.0, 30.0])
@pytest.mark.parametrize("during_render", [False, True])
def test_idle_pacing_counts_each_detection_once_and_recovers_thumb(
    qtbot, tmp_path, monkeypatch, fps, during_render,
):
    from imageguard.ui.app import build_services
    from imageguard.ui.widgets import live_demo_dialog as studio

    monkeypatch.delenv("IMAGEGUARD_LIVE_HANDS_EVERY", raising=False)
    monkeypatch.setenv("IMAGEGUARD_LIVE_HANDS_MAX_AGE_MS", "250")
    monkeypatch.setattr(studio.LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _: None)
    svc, *_ = build_services(db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art")
    dlg = studio.LiveDemoStudioDialog(svc)
    qtbot.addWidget(dlg)
    dlg._live_fps = fps
    runner = dlg._live_hands = hands.LiveHands()
    runner._disabled = False
    frame, points = _thumb_frame(0)
    empty = np.full_like(frame, 77)
    mask = _detect_mask(frame, points)
    det = ((70, 50, 32, 32), 1.0, np.ones((5, 2), np.float32))
    jobs, submitted, pending = [], [], []
    monkeypatch.setattr(dlg._live_render_pool, "start", jobs.append)
    pool_submit = runner._pool.submit

    def submit(fn, *args):
        if fn != runner._detect:
            return pool_submit(fn, *args)
        submitted.append(dlg._live_hand_frame)
        future = Future()
        value = mask if args[0] is frame else None
        if during_render:
            pending.append((future, value))
        else:
            future.set_result((value, 1.0))
        return future

    def compose(*args):
        if pending:
            future, value = pending.pop()
            future.set_result((value, 1.0))
        return (np.full_like(frame, 125), "", True), {}

    monkeypatch.setattr(runner._pool, "submit", submit)
    monkeypatch.setattr(dlg, "_compose_live_frame", compose)
    counts, detected = [], []
    try:
        for seq in range(1, 46):
            raw = empty if seq < 43 else frame
            dlg._submit_live_render(object(), raw, det, None, False, seq, 0, waiting_message="")
            job = jobs.pop()
            result = job._task(job._emit_progress, job.cancelled)
            dlg._live_render_job = None
            counts.append(dlg._live_hand_idle_frames)
            if result.decision.get("hand_pixels"):
                detected.append(seq)
                np.testing.assert_array_equal(result.output[0][65, 86], frame[65, 86])
        assert counts[:40] == [i for i in range(1, 21) for _ in range(2)]
        assert submitted[:21] == list(range(1, 42, 2))
        assert detected == ([43, 44, 45] if fps == 9 else [45])
        assert counts[-1] == 0
    finally:
        dlg._live_render_job = None
        dlg.close()


def test_cached_hand_mask_restores_hand_on_non_submit_frame(
    qtbot, tmp_path, monkeypatch
) -> None:
    from imageguard.ui.app import build_services
    from imageguard.ui.widgets import live_demo_dialog as studio

    monkeypatch.delenv("IMAGEGUARD_LIVE_HANDS_EVERY", raising=False)
    monkeypatch.setattr(
        studio.LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _: None
    )
    services = build_services(
        db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art"
    )
    dlg = studio.LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    frame = np.full((280, 300, 3), 21, np.uint8)
    cached = hands.hand_mask(_open_hand(), frame.shape[:2], hands.HandConfig())
    assert cached is not None
    dlg._live_mesh_requested = False
    dlg._live_hand_frame = 1  # khung kế tiếp (frame 2) không submit theo nhịp 2
    dlg._live_last_hand = cached
    monkeypatch.setattr(
        studio.LiveHands, "submit", lambda *_a, **_k: pytest.fail("không được submit")
    )
    monkeypatch.setattr(
        dlg,
        "_compose_live_frame",
        lambda *_: ((np.full_like(frame, 180), "", True), {}),
    )
    presented = []
    monkeypatch.setattr(
        dlg, "_present_live_frame", lambda _, output, *_args: presented.append(output[0])
    )
    det = ((0, 0, 300, 280), 1.0, np.ones((5, 2), np.float32))
    dlg._submit_live_render(object(), frame, det, None, False, 2, 0, waiting_message="")
    qtbot.waitUntil(lambda: bool(presented), timeout=2000)
    assert (presented[0][55, 100] == 21).all()
    assert (presented[0][0, 0] == 180).all()
    dlg.close()


def test_late_hand_future_is_harvested_for_next_cached_frame(
    qtbot, tmp_path, monkeypatch
) -> None:
    """Future bàn tay xong muộn (sau compose) vẫn phải được dùng cho khung kế tiếp."""
    from concurrent.futures import Future

    from imageguard.ui.app import build_services
    from imageguard.ui.widgets import live_demo_dialog as studio

    monkeypatch.delenv("IMAGEGUARD_LIVE_HANDS_EVERY", raising=False)
    monkeypatch.setattr(
        studio.LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _: None
    )
    services = build_services(
        db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art"
    )
    dlg = studio.LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    frame = np.full((280, 300, 3), 21, np.uint8)
    mask = hands.hand_mask(_open_hand(), frame.shape[:2], hands.HandConfig())
    assert mask is not None
    late_future: Future = Future()

    class _LateHands:
        def __init__(self) -> None:
            self.serial = 0
            self.mask = None

        def submit(self, _frame):
            return late_future

        def latest(self):
            if late_future.done() and self.serial == 0:
                self.mask, _ = late_future.result()
                self.serial = 1
            return self.mask, self.serial

        def close(self) -> None:
            pass

    fake = _LateHands()
    dlg._live_hands = fake
    dlg._live_mesh_requested = False
    monkeypatch.setattr(
        dlg,
        "_compose_live_frame",
        lambda *_: ((np.full_like(frame, 180), "", True), {}),
    )
    presented = []
    monkeypatch.setattr(
        dlg, "_present_live_frame", lambda _, output, *_args: presented.append(output[0])
    )
    det = ((0, 0, 300, 280), 1.0, np.ones((5, 2), np.float32))
    try:
        # Khung 1 (submit): future chưa xong → không chờ, chưa có mask.
        dlg._submit_live_render(object(), frame, det, None, False, 1, 0, waiting_message="")
        qtbot.waitUntil(lambda: len(presented) == 1, timeout=3000)
        assert (presented[0][55, 100] == 180).all()
        assert dlg._live_fit_debug.get("hand_pending") is True
        # Future xong muộn; khung 2 (không submit theo nhịp 2) phải harvest
        # kết quả muộn và phủ bàn tay lên trên.
        late_future.set_result((mask, 12.0))
        dlg._submit_live_render(
            object(), frame.copy(), det, None, False, 2, 0, waiting_message=""
        )
        qtbot.waitUntil(lambda: len(presented) == 2, timeout=3000)
        assert (presented[1][55, 100] == 21).all()
        assert (presented[1][0, 0] == 180).all()
        assert dlg._live_fit_debug.get("hand_cached") is True
    finally:
        dlg._live_render_job = None
        dlg.close()


@pytest.mark.parametrize("late", [False, True])
def test_render_preserves_only_same_frame_hand(qtbot, tmp_path, monkeypatch, late):
    from imageguard.ui.app import build_services
    from imageguard.ui.widgets import live_demo_dialog as studio

    services = build_services(
        db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art"
    )
    monkeypatch.setattr(
        studio.LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _: None
    )
    dlg = studio.LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg._live_mesh_requested = True
    frame = np.full((280, 300, 3), 21, np.uint8)
    future = Future()
    if not late:
        future.set_result(
            (hands.hand_mask(_open_hand(), frame.shape[:2], hands.HandConfig()), 5.0)
        )
    monkeypatch.setattr(
        hands.LiveHands, "submit", lambda _, image: future if image is frame else None
    )
    monkeypatch.setattr(
        dlg,
        "_compose_live_frame",
        lambda *_: ((np.full_like(frame, 180), "", True), {}),
    )
    presented = []
    monkeypatch.setattr(
        dlg,
        "_present_live_frame",
        lambda _, output, *_args: presented.append(output[0]),
    )
    det = ((0, 0, 300, 280), 1.0, np.ones((5, 2), np.float32))
    dlg._submit_live_render(object(), frame, det, None, False, 1, 0, waiting_message="")
    qtbot.waitUntil(lambda: bool(presented), timeout=2000)
    assert (presented[0][55, 100] == (180 if late else 21)).all()
    assert (presented[0][80, 125] == 180).all()
    dlg.close()


def test_expired_cached_hand_mask_is_dropped_and_unlocks_model(
    qtbot, tmp_path, monkeypatch
) -> None:
    """Future bàn tay treo quá hạn: không phủ mask cũ và không khóa model mãi."""
    import time

    from imageguard.ui.app import build_services
    from imageguard.ui.widgets import live_demo_dialog as studio

    services = build_services(
        db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art"
    )
    monkeypatch.setattr(
        studio.LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _: None
    )
    dlg = studio.LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    frame = np.full((280, 300, 3), 21, np.uint8)
    mask = hands.hand_mask(_open_hand(), frame.shape[:2], hands.HandConfig())
    assert mask is not None
    dlg._live_mesh_requested = False
    dlg._live_hand_frame = 1  # khung 2 không submit
    dlg._live_last_hand = mask
    dlg._live_last_hand_at = time.perf_counter() - 10.0
    dlg._live_hand_covers_face = True
    monkeypatch.setattr(
        studio.LiveHands, "submit", lambda *_a, **_k: pytest.fail("không được submit")
    )
    monkeypatch.setattr(
        dlg,
        "_compose_live_frame",
        lambda *_: ((np.full_like(frame, 180), "", True), {}),
    )
    presented = []
    monkeypatch.setattr(
        dlg, "_present_live_frame", lambda _, output, *_args: presented.append(output[0])
    )
    det = ((0, 0, 300, 280), 1.0, np.ones((5, 2), np.float32))
    try:
        dlg._submit_live_render(object(), frame, det, None, False, 2, 0, waiting_message="")
        qtbot.waitUntil(lambda: bool(presented), timeout=2000)
        assert (presented[0][55, 100] == 180).all()
        assert dlg._live_fit_debug.get("hand_cached") is None
        assert dlg._live_hand_covers_face is False
        assert dlg._live_last_hand is None
    finally:
        dlg._live_render_job = None
        dlg.close()


def test_pending_hand_future_does_not_block_render_wait(
    qtbot, tmp_path, monkeypatch
) -> None:
    """Render không được chờ future bàn tay (timeout = 0) để tránh cộng jitter."""
    from imageguard.ui.app import build_services
    from imageguard.ui.widgets import live_demo_dialog as studio

    services = build_services(
        db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art"
    )
    monkeypatch.setattr(
        studio.LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _: None
    )
    dlg = studio.LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    frame = np.full((120, 160, 3), 21, np.uint8)
    seen_timeouts: list[float] = []

    class _NeverDone:
        def done(self) -> bool:
            return False

        def result(self, timeout: float = 0.0):
            seen_timeouts.append(timeout)
            raise TimeoutError

    monkeypatch.setattr(studio.LiveHands, "submit", lambda *_a, **_k: _NeverDone())
    monkeypatch.setattr(
        dlg,
        "_compose_live_frame",
        lambda *_: ((np.full_like(frame, 180), "", True), {}),
    )
    presented = []
    monkeypatch.setattr(
        dlg, "_present_live_frame", lambda _, output, *_args: presented.append(output[0])
    )
    det = ((0, 0, 160, 120), 1.0, np.ones((5, 2), np.float32))
    try:
        dlg._submit_live_render(object(), frame, det, None, False, 1, 0, waiting_message="")
        qtbot.waitUntil(lambda: bool(presented), timeout=2000)
        assert seen_timeouts == [0.0]
        assert dlg._live_fit_debug.get("hand_pending") is True
    finally:
        dlg._live_render_job = None
        dlg.close()
