"""Live finger occlusion, frame ownership and camera retirement."""

import threading
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

from imageguard.evaluation import live_hands as hands


def _open_hand() -> np.ndarray:
    points = [(150, 240)]
    for x in (50, 100, 150, 200, 250):
        points.extend((x, y) for y in (160, 125, 90, 55))
    return np.asarray(points, np.float32)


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
