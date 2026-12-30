"""Tests Phase 2: SharedMemory transport lifecycle, TRT timeout split, GPU IOBinding."""

from __future__ import annotations

import contextlib
import multiprocessing as mp
import os
import pickle
import sys
import sysconfig
import threading
import time
import types
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from imageguard.evaluation import live_swap_process as lsp
from imageguard.evaluation import shm_transport as st
from imageguard.evaluation.shm_transport import (
    LiveSharedArena,
    ShmHeader,
    make_arena_name,
    pack_control,
    pack_header,
    shm_transport_enabled,
    unpack_control,
    unpack_header,
)

# ---------------------------------------------------------------------------
# SharedMemory arena unit tests
# ---------------------------------------------------------------------------


def test_shm_arena_roundtrip_including_control_size() -> None:
    arena = LiveSharedArena.create(generation=7, input_shape=(64, 64, 3))
    attached: LiveSharedArena | None = None
    try:
        assert arena.name.startswith(f"ig_live_{os.getpid()}_7_")
        assert arena.slot_count == 2
        roi = np.random.default_rng(0).integers(0, 255, (24, 32, 3), dtype=np.uint8)
        mesh = np.random.default_rng(1).random((478, 2), dtype=np.float32)
        pts = np.arange(10, dtype=np.float32).reshape(5, 2)
        detection = ((10.0, 12.0, 30.0, 40.0), 0.98, pts)
        header = arena.write_request(
            roi,
            (5, 6, 200, 300),
            mesh_landmarks=mesh,
            crop_only=True,
            detection=detection,
        )
        assert isinstance(header, ShmHeader)
        assert header.seq == 0 and header.slot == 0
        assert header.crop_only and header.has_mesh and header.has_detection
        control = pack_control(header, arena.name)
        assert len(control) < st.SHM_CONTROL_LIMIT == 256
        assert len(pickle.dumps(control, protocol=pickle.HIGHEST_PROTOCOL)) < 256
        parsed_header, parsed_name = unpack_control(control)
        assert parsed_name == arena.name
        assert parsed_header == header
        assert pack_header(header) == control[: len(pack_header(header))]
        assert unpack_header(pack_header(header)) == header

        attached = LiveSharedArena.attach(arena.name)
        with attached.borrow_request(parsed_header) as request:
            assert request.bounds == (5, 6, 200, 300)
            assert request.crop_only is True
            np.testing.assert_array_equal(request.roi, roi)
            assert request.mesh_landmarks is not None
            np.testing.assert_array_equal(request.mesh_landmarks, mesh)
            assert request.detection is not None
            assert request.detection[0] == (10.0, 12.0, 30.0, 40.0)
            assert request.detection[1] == pytest.approx(0.98)
            np.testing.assert_array_equal(request.detection[2], pts)
        # Request views are explicitly released when leaving the context.
        assert request.roi is None and request.mesh_landmarks is None

        crop = np.random.default_rng(2).integers(0, 255, (16, 20, 3), dtype=np.uint8)
        mask = np.random.default_rng(3).random((16, 20), dtype=np.float32)
        geom = np.random.default_rng(4).random((10, 2), dtype=np.float32)
        aux = np.random.default_rng(5).random((16, 20, 2), dtype=np.float32)
        reply_header = attached.write_reply(
            parsed_header,
            crop=crop,
            crop_mask=mask,
            geom=geom,
            aux=aux,
            aux_kind=1,
        )
        assert reply_header.kind == st.KIND_REPLY
        assert reply_header.seq == header.seq and reply_header.slot == header.slot
        reply = arena.read_reply(unpack_header(pack_header(reply_header)))
        np.testing.assert_array_equal(reply.crop, crop)
        np.testing.assert_array_equal(reply.crop_mask, mask)
        assert reply.geom is not None and reply.aux is not None
        np.testing.assert_array_equal(reply.geom, geom)
        np.testing.assert_array_equal(reply.aux, aux)
        # Replies are owned copies detached from the shared mapping.
        reply.crop[0, 0, 0] ^= 0xFF
        again = arena.read_reply(reply_header)
        np.testing.assert_array_equal(again.crop, crop)
    finally:
        if attached is not None:
            attached.close()
        arena.close()
    assert arena.closed and attached is not None and attached.closed
    assert arena._shm is None and attached._shm is None


def test_shm_double_buffer_slot_alternation_and_isolation() -> None:
    arena = LiveSharedArena.create(generation=1, input_shape=(16, 16, 3))
    attached = LiveSharedArena.attach(arena.name)
    try:
        frame_a = np.full((8, 8, 3), 11, np.uint8)
        frame_b = np.full((8, 8, 3), 22, np.uint8)
        frame_c = np.full((8, 8, 3), 33, np.uint8)
        ha = arena.write_request(frame_a, (0, 0, 8, 8), crop_only=True)
        hb = arena.write_request(frame_b, (0, 0, 8, 8), crop_only=True)
        assert (ha.seq, ha.slot) == (0, 0)
        assert (hb.seq, hb.slot) == (1, 1)
        with attached.borrow_request(ha) as req:
            np.testing.assert_array_equal(req.roi, frame_a)
        with attached.borrow_request(hb) as req:
            np.testing.assert_array_equal(req.roi, frame_b)
        hc = arena.write_request(frame_c, (0, 0, 8, 8), crop_only=True)
        assert (hc.seq, hc.slot) == (2, 0)
        # Slot 0 was overwritten, slot 1 still holds frame_b.
        with attached.borrow_request(hc) as req:
            np.testing.assert_array_equal(req.roi, frame_c)
        with attached.borrow_request(hb) as req:
            np.testing.assert_array_equal(req.roi, frame_b)

        # Replies alternate the same way and remain isolated per slot.
        crop_a = np.full((8, 8, 3), 1, np.uint8)
        crop_b = np.full((8, 8, 3), 2, np.uint8)
        mask = np.ones((8, 8), np.float32)
        ra = attached.write_reply(ha, crop=crop_a, crop_mask=mask)
        rb = attached.write_reply(hb, crop=crop_b, crop_mask=mask)
        assert (ra.slot, rb.slot) == (0, 1)
        rep_a = arena.read_reply(ra)
        rep_b = arena.read_reply(rb)
        np.testing.assert_array_equal(rep_a.crop, crop_a)
        np.testing.assert_array_equal(rep_b.crop, crop_b)
    finally:
        attached.close()
        arena.close()


def test_shm_cleanup_is_buffererror_free_and_idempotent() -> None:
    for i in range(10):
        arena = LiveSharedArena.create(generation=i, input_shape=(32, 32, 3))
        attached = LiveSharedArena.attach(arena.name)
        roi = np.full((16, 16, 3), i, np.uint8)
        header = arena.write_request(
            roi,
            (0, 0, 16, 16),
            crop_only=True,
            mesh_landmarks=np.zeros((4, 2), np.float32),
            detection=((0.0, 0.0, 16.0, 16.0), 0.9, np.zeros((5, 2), np.float32)),
        )
        borrowed = None
        with attached.borrow_request(header) as request:
            borrowed = request
            assert request.roi is not None
        # Keeping the request object after exit must not keep exported views alive.
        assert borrowed.roi is None and borrowed.mesh_landmarks is None
        crop = np.zeros((8, 8, 3), np.uint8)
        mask = np.ones((8, 8), np.float16)
        reply_header = attached.write_reply(
            header,
            crop=crop,
            crop_mask=mask,
            geom=np.zeros((4, 2), np.float32),
            aux=np.zeros((8, 8), np.float16),
            aux_kind=2,
        )
        reply = arena.read_reply(reply_header)
        assert reply.crop_mask.dtype == np.float16
        # No BufferError on close even after views/copies were created.
        attached.close()
        attached.close()
        arena.close()
        arena.close()
        assert arena.closed and attached.closed
        assert arena._shm is None and attached._shm is None


def test_shm_unique_naming_validation_and_env_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    a = make_arena_name(3, pid=123, nonce="abcdef01")
    b = make_arena_name(3, pid=123, nonce="abcdef02")
    c = make_arena_name(4, pid=123, nonce="abcdef01")
    assert a == "ig_live_123_3_abcdef01"
    assert len({a, b, c}) == 3
    assert make_arena_name(-5, pid=1, nonce="ff").startswith("ig_live_1_0_")
    with pytest.raises(ValueError):
        st.validate_arena_name("bad/name")
    with pytest.raises(ValueError):
        st.validate_arena_name("ig_live_" + "x" * 100)

    monkeypatch.delenv("IMAGEGUARD_LIVE_SHM", raising=False)
    assert shm_transport_enabled() is True
    for value in ("0", "false", "off", "no", "disabled"):
        monkeypatch.setenv("IMAGEGUARD_LIVE_SHM", value)
        assert shm_transport_enabled() is False
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHM", "1")
    assert shm_transport_enabled() is True

    arenas = [LiveSharedArena.create(generation=9) for _ in range(2)]
    try:
        assert arenas[0].name != arenas[1].name
        assert all(arena.name.startswith(f"ig_live_{os.getpid()}_9_") for arena in arenas)
    finally:
        for arena in arenas:
            arena.close()


# ---------------------------------------------------------------------------
# Child process termination / crash cleanup
# ---------------------------------------------------------------------------


def _attach_and_block_worker(name: str, conn: object) -> None:
    try:
        arena = LiveSharedArena.attach(name)
    except Exception:  # noqa: BLE001 - report attach failure to parent test
        conn.send_bytes(b"attach-failed")  # type: ignore[attr-defined]
        conn.close()  # type: ignore[attr-defined]
        return
    try:
        conn.send_bytes(b"ready")  # type: ignore[attr-defined]
        if conn.recv_bytes() == b"crash":  # type: ignore[attr-defined]
            os._exit(17)  # Skip Python finalizers while the mapping is still live.
    except (EOFError, OSError):
        pass
    finally:
        arena.close()
        conn.close()  # type: ignore[attr-defined]


def _crash_after_attach_worker(conn: object) -> None:
    try:
        message = pickle.loads(conn.recv_bytes())  # type: ignore[attr-defined]
        if isinstance(message, (bytes, bytearray)):
            control = bytes(message)
        else:
            control = bytes(message[1])  # type: ignore[index]
        _header, name = unpack_control(control)
        with LiveSharedArena.attach(name):
            os._exit(17)
    except BaseException:  # noqa: BLE001 - simulate hard child crash
        os._exit(18)


def test_shm_child_terminate_does_not_leak_handles() -> None:
    _exercise_shm_lifecycle(["terminate"] * 3)


@pytest.mark.skipif(
    os.environ.get("IMAGEGUARD_TEST_SHM_SOAK") != "1",
    reason="Opt in to 50 independent child launches with IMAGEGUARD_TEST_SHM_SOAK=1",
)
def test_shm_50_cycles_normal_exit_crash_and_terminate() -> None:
    _exercise_shm_lifecycle(["close", "crash", "terminate"] * 16 + ["close", "crash"])


def _exercise_shm_lifecycle(actions: list[str]) -> None:
    ctx = mp.get_context("spawn")
    for action in actions:
        arena = LiveSharedArena.create(generation=11, input_shape=(16, 16, 3))
        name = arena.name
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        process = ctx.Process(
            target=_attach_and_block_worker, args=(name, child_conn), daemon=True
        )
        try:
            process.start()
            child_conn.close()
            assert parent_conn.poll(15.0), "child did not attach to SharedMemory"
            assert parent_conn.recv_bytes() == b"ready"
            assert process.is_alive()
            if action == "terminate":
                process.terminate()
            else:
                parent_conn.send_bytes(action.encode("ascii"))
            process.join(timeout=5.0)
            assert process.exitcode is not None
            if action == "close":
                assert process.exitcode == 0
            elif action == "crash":
                assert process.exitcode == 17
            else:
                assert process.exitcode != 0
            parent_conn.close()
            arena.close()
            assert arena.closed
            # Reusing the same name proves the terminated child released its
            # mapping handle and parent close/unlink completed cleanly.
            reopened = LiveSharedArena.create(
                generation=11, input_shape=(16, 16, 3), name=name
            )
            reopened.close()
        finally:
            with contextlib.suppress(Exception):
                child_conn.close()
            with contextlib.suppress(Exception):
                parent_conn.close()
            if process.is_alive():
                process.terminate()
                process.join(timeout=2.0)
            with contextlib.suppress(Exception):
                process.close()
            with contextlib.suppress(Exception):
                arena.close()


def test_live_process_child_crash_closes_shm_arena(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[str] = []
    real_create = lsp.LiveSharedArena.create

    def _recording_create(cls: type[LiveSharedArena], **kwargs: object) -> LiveSharedArena:
        arena = real_create(**kwargs)  # type: ignore[arg-type]
        created.append(arena.name)
        return arena

    monkeypatch.setattr(lsp.LiveSharedArena, "create", classmethod(_recording_create))
    monkeypatch.setattr(lsp, "_serve", _crash_after_attach_worker)
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHM", "1")
    client = lsp.LiveSwapProcess()
    frame = np.zeros((320, 320, 3), dtype=np.uint8)
    pts = np.array(
        [[140, 150], [180, 150], [160, 170], [145, 195], [175, 195]], np.float32
    )
    detection = ((130, 130, 60, 80), 0.99, pts)
    mesh = np.stack(
        [np.linspace(145, 175, 478), np.linspace(150, 190, 478)], axis=1
    ).astype(np.float32)
    try:
        with pytest.raises(lsp.LiveModelProcessError):
            client.swap(
                frame, crop_only=True, mesh_landmarks=mesh, face_detection=detection
            )
        assert created, "SHM request should have created an arena"
        assert client._arena is None
        assert client._process is None
        reopened = LiveSharedArena.create(
            generation=0, input_shape=(16, 16, 3), name=created[0]
        )
        reopened.close()
    finally:
        with contextlib.suppress(Exception):
            client.close()


# ---------------------------------------------------------------------------
# LiveSwapProcess integration + Pipe fallback
# ---------------------------------------------------------------------------


class _FakeMetricPose:
    def __init__(self, tag: str) -> None:
        self.tag = tag

    def crop(self, *_args: object, **_kwargs: object) -> None:
        return None


class _FakeModels:
    instances: ClassVar[list[_FakeModels]] = []
    crop_shape: ClassVar[tuple[int, int, int]] = (32, 32, 3)

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        type(self).instances.append(self)

    def warmup_hyperswap(self, *args: object, **kwargs: object) -> dict[str, object]:
        return {"providers": {}, "warm_ms": 1.0}

    def prepare_realtime(self, *args: object, **kwargs: object) -> None:
        return None

    def prepare_full(self, *args: object, **kwargs: object) -> None:
        return None

    def swap_realtime(self, *args: object, **kwargs: object):
        return None, {"route": "pipe-full"}

    def swap_realtime_roi(
        self,
        roi: np.ndarray,
        bounds: tuple[int, int, int, int],
        crop_only: bool,
        mesh: np.ndarray | None,
        detection: object,
        metric_pose: object = None,
    ):
        self.calls.append(
            {
                "roi_shape": roi.shape,
                "bounds": bounds,
                "crop_only": crop_only,
                "mesh_shape": None if mesh is None else mesh.shape,
                "detection": detection,
                "metric_pose": metric_pose,
            }
        )
        h, w, _ = self.crop_shape
        crop = np.full((h, w, 3), 77, np.uint8)
        mask = np.full((h, w), 0.25, np.float32)
        geom = np.arange(10 * 2, dtype=np.float32).reshape(10, 2)
        offsets = np.ones((h, w, 2), np.float32) * 0.5
        meta = {
            "crop_only": True,
            "face_crop": crop,
            "crop_mask": mask,
            "crop_mat": np.eye(2, 3, dtype=np.float32),
            "maskf": None,
            "generated_mesh": geom,
            "crop_fit_offsets": offsets,
            "gate_reason": "ok",
        }
        return crop, meta

    def swap_full(self, *args: object, **kwargs: object):
        return None, {}

    def precompile_tensorrt(self, *args: object, **kwargs: object) -> dict[str, object]:
        return {"providers": {}, "warm_ms": 1.0}

    def close(self) -> None:
        return None


def _live_fixture() -> tuple[np.ndarray, tuple[object, ...], np.ndarray]:
    frame = np.zeros((320, 320, 3), dtype=np.uint8)
    pts = np.array(
        [[140, 150], [180, 150], [160, 170], [145, 195], [175, 195]], np.float32
    )
    detection = ((130, 130, 60, 80), 0.99, pts)
    mesh = np.stack(
        [np.linspace(145, 175, 478), np.linspace(150, 190, 478)], axis=1
    ).astype(np.float32)
    return frame, detection, mesh


@contextlib.contextmanager
def _running_fake_serve(monkeypatch: pytest.MonkeyPatch):
    _FakeModels.instances.clear()
    _FakeModels.crop_shape = (32, 32, 3)
    parent, child = mp.get_context("spawn").Pipe(duplex=True)
    monkeypatch.setattr(lsp, "_LiveModels", _FakeModels)
    thread = threading.Thread(target=lsp._serve, args=(child,), daemon=True)
    thread.start()
    client = lsp.LiveSwapProcess()
    client._conn = parent
    try:
        yield client
    finally:
        # Unlike a spawned process, the thread shares the exact child handle.
        # Signal EOF via the parent. Only _serve may close its pending read.
        client.close(wait=True)
        thread.join(timeout=3.0)
        assert not thread.is_alive(), "live test worker did not exit after EOF"
        assert child.closed


def test_fake_serve_only_reader_closes_child_pipe(monkeypatch):
    """Observe ownership without actually closing a pending Windows read."""
    reading = threading.Event()
    closed_by_reader = []
    serve = lsp._serve

    def observe(conn):
        owner = threading.current_thread()
        recv, close = conn.recv_bytes, conn.close

        def read():
            reading.set()
            return recv()

        def record_close():
            is_reader = threading.current_thread() is owner
            closed_by_reader.append(is_reader)
            if is_reader:
                close()

        monkeypatch.setattr(conn, "recv_bytes", read)
        monkeypatch.setattr(conn, "close", record_close)
        serve(conn)

    monkeypatch.setattr(lsp, "_serve", observe)
    with _running_fake_serve(monkeypatch):
        assert reading.wait(timeout=5)
    assert closed_by_reader == [True]


def test_live_worker_priority_wraps_request_loop(monkeypatch):
    calls = []

    def change(expected, target):
        calls.append((expected, target))
        return True

    monkeypatch.setattr(lsp, "_change_live_priority", change)
    frame, detection, mesh = _live_fixture()
    with _running_fake_serve(monkeypatch) as client:
        client.swap(frame, crop_only=True, mesh_landmarks=mesh, face_detection=detection)
        assert calls == [(0x20, 0x8000)]
    assert calls == [(0x20, 0x8000), (0x8000, 0x20)]


@pytest.mark.parametrize(
    "initial,allowed,external,updates",
    [(0x20, True, None, [0x8000, 0x20]), (0x20, True, 0x80, [0x8000]),
     (0x20, False, None, [0x8000]), (0x80, True, None, []), (0x4000, True, None, [])],
)
def test_live_priority_uses_pointer_width_and_preserves_external_choice(
    monkeypatch, initial, allowed, external, updates,
):
    import ctypes
    from unittest.mock import Mock

    api = Mock()
    handle = ctypes.c_void_p(-1).value
    api.GetCurrentProcess.return_value = handle
    api.GetPriorityClass.return_value = initial

    def change(proc, priority):
        assert proc == handle
        if allowed:
            api.GetPriorityClass.return_value = priority
        return int(allowed)

    api.SetPriorityClass.side_effect = change
    monkeypatch.setattr(lsp, "sys", types.SimpleNamespace(platform="win32"))
    monkeypatch.setattr(ctypes, "WinDLL", lambda _lib: api, raising=False)
    with pytest.raises(ValueError, match="interrupted"), lsp.live_process_priority():
        if external is not None:
            api.GetPriorityClass.return_value = external
        raise ValueError("interrupted")
    assert api.GetCurrentProcess.restype is ctypes.c_void_p
    assert api.GetPriorityClass.argtypes[0] is ctypes.c_void_p
    assert api.SetPriorityClass.argtypes[0] is ctypes.c_void_p
    assert [call.args[1] for call in api.SetPriorityClass.call_args_list] == updates
    assert api.GetPriorityClass.return_value == (external if external is not None else initial)


@pytest.mark.parametrize("mode", ["shared", "pipe", "edge", "retry"])
def test_generated_clock_with_3d_pose_reaches_model(monkeypatch, mode):
    from imageguard.evaluation.live_metric_pose import LiveMetricPose

    shared = mode in ("shared", "retry")
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHM", "1" if shared else "0")
    frame = np.zeros((720, 1280, 3), np.uint8)
    _, detection, mesh = _live_fixture()
    pose = LiveMetricPose(np.eye(3), np.array([0.0, 0.0, -50.0]), np.ones((5, 3)))
    transform = np.eye(2, 3)
    if mode != "edge":
        transform[:, 2] = -32
    monkeypatch.setattr(LiveMetricPose, "crop", lambda *_: (transform, 0.0))
    if mode == "retry":
        def refuse(*_args):
            raise OSError("mapping unavailable")

        monkeypatch.setattr(lsp.LiveSharedArena, "attach", refuse)
    if mode == "edge":
        def full_frame(self, image, crop_only, mesh, det, packet):
            assert image.shape == frame.shape
            self.calls.append({"metric_pose": packet})
            return None, {}

        monkeypatch.setattr(_FakeModels, "swap_realtime", full_frame)
    models = lsp._LiveModels()
    models._fast = types.SimpleNamespace(swap=lambda image, **kw: (None, kw))
    with _running_fake_serve(monkeypatch) as client:
        for stamp in (24.625, None, 24.751):
            client.swap(
                frame, crop_only=True, mesh_landmarks=mesh, face_detection=detection,
                metric_pose=pose, captured_at=stamp,
            )
            assert (client._arena is not None) is (mode == "shared")
            if mode == "retry":
                assert client._shm_failed
            call, = _FakeModels.instances[-1].calls
            _FakeModels.instances[-1].calls.clear()
            packet = call["metric_pose"]
            _, kwargs = models.swap_realtime(frame, True, mesh, detection, packet)
            assert kwargs.get("captured_at") == stamp
            np.testing.assert_array_equal(kwargs["metric_pose"].anchors, pose.anchors)
            assert pose.captured_at is None


@pytest.mark.parametrize("shared", [True, False])
def test_capture_clock_survives_v1_transport_and_model_dispatch(monkeypatch, shared):
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHM", "1" if shared else "0")
    frame, detection, mesh = _live_fixture()
    models = lsp._LiveModels()
    calls = []

    class Swapper:
        def swap(self, image, **kwargs):
            calls.append(kwargs)
            return None, {}

    models._fast = Swapper()
    with _running_fake_serve(monkeypatch) as client:
        client.swap(frame, crop_only=True, mesh_landmarks=mesh, face_detection=detection, captured_at=24.625)
        assert (client._arena is not None) is shared
        call, = _FakeModels.instances[-1].calls
        models.swap_realtime(frame, True, mesh, detection, call["metric_pose"])
        assert calls[0]["captured_at"] == 24.625
        assert "metric_pose" not in calls[0]


@pytest.mark.parametrize("mode", ["shared", "disabled", "allocation", "attach", "small"])
def test_capture_clock_720p_preserves_fallback_and_large_face_pixels(monkeypatch, mode):
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHM", "0" if mode == "disabled" else "1")
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[360, 640] = (33, 55, 77)
    frame[0, 0] = (1, 2, 3)
    span = 55 if mode == "small" else 110
    pts = np.float32([[-0.5, 0], [0.5, 0], [0, 0.44], [-0.41, 0.9], [0.41, 0.9]])
    pts = pts * span + np.float32([640, 325])
    det = ((640 - span, 325 - span, 2 * span, round(2.5 * span)), 0.98, pts)
    mesh = np.tile(np.float32([640, 360]), (478, 1))
    compact, bounds = lsp._compact_frame_roi(frame, det, mesh)
    seen = []
    original = _FakeModels.swap_realtime_roi

    def capture(self, roi, *args):
        seen.append(roi.copy())
        return original(self, roi, *args)

    monkeypatch.setattr(_FakeModels, "swap_realtime_roi", capture)
    if mode == "attach":
        def refuse(*_args):
            raise OSError("mapping unavailable")

        monkeypatch.setattr(lsp.LiveSharedArena, "attach", refuse)
    with _running_fake_serve(monkeypatch) as client:
        if mode == "allocation":
            monkeypatch.setattr(client, "_ensure_arena", lambda _shape: None)
        result, meta = client.swap(
            frame, crop_only=True, face_detection=det, mesh_landmarks=mesh, captured_at=9.75,
        )
        call, = _FakeModels.instances[-1].calls
        assert result is not None and meta["generated_mesh"].shape == (10, 2)
        assert call["metric_pose"].captured_at == 9.75
        assert call["bounds"] == ((0, 0, 720, 1280) if mode == "shared" else bounds)
        np.testing.assert_array_equal(seen[0], frame if mode == "shared" else compact)
        assert (client._arena is not None) == (mode in {"shared", "small"})


@pytest.mark.parametrize("mode", ["shared", "disabled", "allocation", "attach"])
def test_metric_720p_shared_input_avoids_duplicate_projection(monkeypatch, mode):
    from imageguard.evaluation.live_metric_pose import LiveMetricPose

    monkeypatch.setenv("IMAGEGUARD_LIVE_SHM", "0" if mode == "disabled" else "1")
    frame = np.zeros((720, 1280, 3), np.uint8)
    _, (bbox, conf, pts), mesh = _live_fixture()
    shift = np.float32([480, 200])
    det = ((bbox[0] + 480, bbox[1] + 200, *bbox[2:]), conf, pts + shift)
    pose = LiveMetricPose(np.eye(3), np.array([0.0, 0.0, -50.0]), np.ones((5, 3)))
    projections = []

    def project(*args):
        projections.append(1)

    monkeypatch.setattr(LiveMetricPose, "crop", project)
    if mode == "attach":
        def refuse(*_args):
            raise OSError("mapping unavailable")

        monkeypatch.setattr(lsp.LiveSharedArena, "attach", refuse)
    with _running_fake_serve(monkeypatch) as client:
        if mode == "allocation":
            monkeypatch.setattr(client, "_ensure_arena", lambda _shape: None)
        _, meta = client.swap(
            frame, crop_only=True, face_detection=det, mesh_landmarks=mesh + shift, metric_pose=pose,
        )
        assert meta["face_crop"].shape == (32, 32, 3)
        call, = _FakeModels.instances[-1].calls
        assert call["metric_pose"].translation[2] == -50
        if mode == "shared":
            assert not projections
            assert call["roi_shape"] == frame.shape
            assert call["bounds"] == (0, 0, 720, 1280)
        else:
            assert projections == [1]
            assert call["bounds"] == (494, 204, 720, 1280)
            assert call["roi_shape"] == (292, 292, 3)


def test_live_swap_process_shm_request_reply_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHM", "1")
    frame, detection, mesh = _live_fixture()
    with _running_fake_serve(monkeypatch) as client:
        result, meta = client.swap(
            frame,
            crop_only=True,
            mesh_landmarks=mesh,
            face_detection=detection,
            metric_pose=_FakeMetricPose("roundtrip"),
        )
        assert client._arena is not None and not client._arena.closed
        arena_name = client._arena.name
        assert result is not None
        assert result is meta["face_crop"]
        np.testing.assert_array_equal(result, np.full((32, 32, 3), 77, np.uint8))
        np.testing.assert_array_equal(meta["crop_mask"], np.full((32, 32), 0.25, np.float32))
        np.testing.assert_array_equal(meta["generated_mesh"], np.arange(20, dtype=np.float32).reshape(10, 2))
        np.testing.assert_array_equal(
            meta["crop_fit_offsets"], np.full((32, 32, 2), 0.5, np.float32)
        )
        assert "face_crop" in meta and "crop_mask" in meta
        assert _FakeModels.instances
        call = _FakeModels.instances[-1].calls[-1]
        assert call["roi_shape"][0] > 32 and call["roi_shape"][2] == 3
        assert call["bounds"] == (14, 4, 320, 320)
        assert call["crop_only"] is True
        assert call["mesh_shape"] == (478, 2)
        assert isinstance(call["metric_pose"], _FakeMetricPose)
        assert call["metric_pose"].tag == "roundtrip"
        assert call["detection"][0] == (130.0, 130.0, 60.0, 80.0)

        # Next frame reuses the same arena and alternates slots.
        result2, meta2 = client.swap(
            frame, crop_only=True, mesh_landmarks=mesh, face_detection=detection
        )
        assert result2 is not None and result2 is meta2["face_crop"]
        assert client._arena is not None and client._arena.name == arena_name


def test_live_glasses_keep_pose_offsets_rim_and_motion_out_of_pipe(monkeypatch):
    from imageguard.evaluation.live_metric_pose import LiveMetricPose

    monkeypatch.setenv("IMAGEGUARD_LIVE_SHM", "1")
    frame, detection, mesh = _live_fixture()
    pose = LiveMetricPose(np.eye(3), np.array([0.0, 0.0, -50.0]), np.ones((5, 3)))
    original = _FakeModels.swap_realtime_roi

    def with_glasses(self, *args):
        crop, meta = original(self, *args)
        index = len(self.calls)
        meta["crop_rim"] = np.full(crop.shape[:2], index, np.float32) if index != 2 else None
        meta["motion_ref"] = np.full((128, 128), index, np.uint8)
        meta["generated_anchors"] = np.full((5, 2), index, np.float64)
        meta["providers"] = {"hyperswap": ["CUDAExecutionProvider"]}
        return crop, meta

    monkeypatch.setattr(_FakeModels, "swap_realtime_roi", with_glasses)
    with _running_fake_serve(monkeypatch) as client:
        _FakeModels.crop_shape = (256, 256, 3)
        conn = client._conn
        lengths = []

        def send(data):
            lengths.append(len(data))
            conn.send_bytes(data)

        def receive():
            data = conn.recv_bytes()
            lengths.append(len(data))
            return data

        tap = types.SimpleNamespace(send_bytes=send, recv_bytes=receive)
        replies = []
        for _ in range(3):
            ok, (result, meta) = client._send_request_roundtrip(
                tap, "swap_realtime_roi", (frame[:, 5:305], (5, 0, 320, 320), True, mesh, detection, pose)
            )
            assert ok and result is meta["face_crop"]
            replies.append(meta)
        assert len(lengths) == 6 and max(lengths) < 256
        for call in _FakeModels.instances[-1].calls:
            np.testing.assert_array_equal(call["metric_pose"].translation, pose.translation)
            np.testing.assert_array_equal(call["metric_pose"].anchors, pose.anchors)
            assert call["roi_shape"] == (320, 300, 3)
    # The first slot has been overwritten and closed. None of its arrays may alias it.
    for i, meta in enumerate(replies, 1):
        assert meta["providers"] == {"hyperswap": ["CUDAExecutionProvider"]}
        np.testing.assert_array_equal(meta["crop_fit_offsets"], np.full((256, 256, 2), 0.5, np.float32))
        np.testing.assert_array_equal(meta["generated_anchors"], np.full((5, 2), i, np.float64))
        np.testing.assert_array_equal(meta["motion_ref"], np.full((128, 128), i, np.uint8))
        if i != 2:
            np.testing.assert_array_equal(meta["crop_rim"], np.full((256, 256), i, np.float32))
        else:
            assert meta["crop_rim"] is None


def test_live_large_face_uses_same_arena_without_cutting_frame_edges(monkeypatch):
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHM", "1")
    frame, _, mesh = _live_fixture()
    frame[0, 0] = [42, 21, 15]
    points = np.float32([[80, 90], [200, 90], [128, 130], [96, 175], [160, 175]])
    detection = ((0, 0, 290, 260), 0.95, points)
    assert lsp._compact_frame_roi(frame, detection, mesh) is None
    with _running_fake_serve(monkeypatch) as client:
        result, _ = client.swap(frame, crop_only=True, face_detection=detection, mesh_landmarks=mesh)
        assert client._arena is not None and result is not None
        assert _FakeModels.instances[-1].calls[0]["bounds"] == (0, 0, 320, 320)


def test_full_frame_pipe_fallback_keeps_original_rpc_on_allocation_failure(monkeypatch):
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHM", "1")
    frame, _, mesh = _live_fixture()
    points = np.float32([[80, 90], [200, 90], [128, 130], [96, 175], [160, 175]])
    detection = ((0, 0, 290, 260), 0.95, points)
    with _running_fake_serve(monkeypatch) as client:
        monkeypatch.setattr(client, "_ensure_arena", lambda shape: None)
        _, meta = client.swap(frame, crop_only=True, face_detection=detection, mesh_landmarks=mesh)
        assert meta["route"] == "pipe-full"
        assert not _FakeModels.instances[-1].calls


def test_failed_fit_keeps_original_mesh_after_slot_reuse(monkeypatch):
    """An asynchronous fit can outlive a failing mask computation."""
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHM", "1")
    frame, detection, mesh = _live_fixture()
    original = _FakeModels.swap_realtime_roi
    delayed = []

    def fail_once(self, *args):
        if not delayed:
            delayed.append(args[3])
            raise RuntimeError("mask failure")
        return original(self, *args)

    monkeypatch.setattr(_FakeModels, "swap_realtime_roi", fail_once)
    with _running_fake_serve(monkeypatch) as client:
        for i in range(3):
            ok, _ = client._send_request_roundtrip(
                client._conn, "swap_realtime_roi", (frame, (0, 0, 320, 320), True, mesh + i, detection),
            )
            assert ok == (i != 0)
        assert client._arena is not None
        observed = delayed.pop().copy()
    np.testing.assert_array_equal(observed, mesh)


def test_shm_field_record_is_bounded_and_cannot_follow_a_reused_slot():
    from dataclasses import replace

    frame = np.zeros((8, 8, 3), np.uint8)
    with LiveSharedArena.create(input_shape=frame.shape) as arena:
        request = arena.write_request(frame, (0, 0, 8, 8), crop_only=True)
        arena.write_fields(request, {"rotation": np.eye(3)})
        with pytest.raises(ValueError, match="Stale"):
            arena.read_fields(replace(request, kind=st.KIND_REPLY))
        with pytest.raises(ValueError, match="Stale"):
            arena.read_fields(replace(request, seq=request.seq + 2))
        with pytest.raises(ValueError, match="capacity"):
            arena.write_fields(request, {"label": "a" * st._FIELDS_META_BYTES})
        with pytest.raises(ValueError, match="array"):
            arena.write_fields(request, {"oversize": np.empty(st._FIELDS_ARRAY_BYTES + 1, np.uint8)})
        arena.write_fields(request, {"rotation": np.eye(3)})
        arena.write_request(frame, (0, 0, 8, 8), crop_only=True)
        later = arena.write_request(frame, (0, 0, 8, 8), crop_only=True)
        assert request.slot == later.slot
        with pytest.raises(ValueError, match="Stale"):
            arena.read_fields(request)
        reply = arena.write_reply(
            later, crop=frame, crop_mask=np.ones((8, 8), np.float32), aux=np.ones((2, 2), np.float32),
        )
        with pytest.raises(ValueError, match="aux_shape"):
            arena.read_reply(replace(reply, aux_shape=(512, 512, 0)))


@pytest.mark.parametrize("extra", [None, {"nested": (1, 2)}, {1: "first", "1": "second"}])
def test_unsupported_reply_falls_back_without_a_second_model_call(monkeypatch, extra):
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHM", "1")
    frame, detection, mesh = _live_fixture()
    original = _FakeModels.swap_realtime_roi

    def instrumented(self, *args):
        crop, meta = original(self, *args)
        meta["stage_crops"] = {"debug": crop.copy()} if extra is None else extra
        return crop, meta

    monkeypatch.setattr(_FakeModels, "swap_realtime_roi", instrumented)
    with _running_fake_serve(monkeypatch) as client:
        result, meta = client.swap(frame, crop_only=True, mesh_landmarks=mesh, face_detection=detection)
        assert len(_FakeModels.instances[-1].calls) == 1
        assert not client._shm_failed
        if extra is None:
            np.testing.assert_array_equal(result, meta["stage_crops"]["debug"])
        else:
            assert meta["stage_crops"] == extra


def test_live_swap_process_shm_env_flag_falls_back_to_pipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHM", "0")
    frame, detection, mesh = _live_fixture()
    with _running_fake_serve(monkeypatch) as client:
        result, meta = client.swap(
            frame,
            crop_only=True,
            mesh_landmarks=mesh,
            face_detection=detection,
            metric_pose=_FakeMetricPose("pipe"),
        )
        assert result is not None
        assert result is meta["face_crop"]
        assert client._arena is None
        assert _FakeModels.instances
        call = _FakeModels.instances[-1].calls[-1]
        assert isinstance(call["metric_pose"], _FakeMetricPose)
        assert call["metric_pose"].tag == "pipe"
        assert call["bounds"] == (14, 4, 320, 320)


def test_live_swap_process_shm_create_failure_falls_back_to_pipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHM", "1")

    def _refuse(cls: type[LiveSharedArena], **kwargs: object) -> LiveSharedArena:
        raise OSError("SharedMemory bị từ chối")

    monkeypatch.setattr(lsp.LiveSharedArena, "create", classmethod(_refuse))
    frame, detection, mesh = _live_fixture()
    with _running_fake_serve(monkeypatch) as client:
        result, meta = client.swap(
            frame, crop_only=True, mesh_landmarks=mesh, face_detection=detection
        )
        assert result is not None and result is meta["face_crop"]
        assert client._shm_failed is True
        assert client._arena is None
        # Subsequent frames stay on the pipe fallback without retrying create.
        result2, _meta2 = client.swap(
            frame, crop_only=True, mesh_landmarks=mesh, face_detection=detection
        )
        assert result2 is not None
        assert client._shm_failed is True


def test_live_swap_process_shm_attach_failure_retries_via_pipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHM", "1")

    def _fail_attach(cls: type[LiveSharedArena], name: str) -> LiveSharedArena:
        raise FileNotFoundError(name)

    monkeypatch.setattr(lsp.LiveSharedArena, "attach", classmethod(_fail_attach))
    frame, detection, mesh = _live_fixture()
    with _running_fake_serve(monkeypatch) as client:
        result, meta = client.swap(
            frame, crop_only=True, mesh_landmarks=mesh, face_detection=detection
        )
        assert result is not None and result is meta["face_crop"]
        assert client._arena is None
        assert client._shm_failed is True
        call = _FakeModels.instances[-1].calls[-1]
        assert call["bounds"] == (14, 4, 320, 320)


def test_alternating_roi_keeps_both_dimensions_within_hd_capacity(monkeypatch):
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHM", "1")
    client = lsp.LiveSwapProcess()
    try:
        wide, tall = (550, 770, 3), (699, 710, 3)
        first = client._ensure_arena(wide)
        grown = client._ensure_arena(tall)
        assert first is not None and first.closed and grown is not None
        for shape in (wide, tall, wide, tall):
            assert client._ensure_arena(shape) is grown
            roi = np.full(shape, 27, np.uint8)
            header = grown.write_request(roi, (5, 6, 720, 1280))
            with grown.borrow_request(header) as request:
                np.testing.assert_array_equal(request.roi, roi)
        # A change of input format must not combine two oversized axes.
        bigger = client._ensure_arena((512, 2304, 3))
        assert bigger is not None and bigger.input_shape == (512, 2304, 3)
        portrait = client._ensure_arena((1280, 512, 3))
        assert portrait is not None and portrait.input_shape == (1280, 512, 3)
    finally:
        client._close_arena()


def test_live_process_arena_grows_for_large_roi(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMAGEGUARD_LIVE_SHM", "1")
    client = lsp.LiveSwapProcess()
    arena = client._ensure_arena((600, 600, 3))
    assert arena is not None
    assert arena.input_shape[:2] >= (600, 600)
    try:
        assert client._ensure_arena((292, 292, 3)) is arena
        bigger = client._ensure_arena((700, 700, 3))
        assert bigger is not None and bigger is not arena
        assert arena.closed
        assert bigger.input_shape[:2] >= (700, 700)
    finally:
        client._close_arena()


def test_shm_reply_encoder_rejects_non_compact_payload() -> None:
    arena = LiveSharedArena.create(generation=0, input_shape=(16, 16, 3))
    try:
        header = arena.write_request(
            np.zeros((8, 8, 3), np.uint8), (0, 0, 8, 8), crop_only=True
        )
        crop = np.zeros((8, 8, 3), np.uint8)
        mask = np.ones((8, 8), np.float32)
        full_meta = {
            "crop_only": True,
            "face_crop": crop,
            "crop_mask": mask,
            "maskf": np.ones((100, 100), np.float32),
        }
        assert lsp._encode_shm_reply(arena, header, (crop, full_meta)) is None
        detached = {
            "crop_only": True,
            "face_crop": crop,
            "crop_mask": mask,
            "maskf": None,
        }
        assert lsp._encode_shm_reply(arena, header, (crop.copy(), detached)) is None
    finally:
        arena.close()


# ---------------------------------------------------------------------------
# TensorRT timeout split / warmup heartbeat / precompile hook
# ---------------------------------------------------------------------------


class _ScriptedConnection:
    def __init__(self, responses: list[object], on_recv=None) -> None:
        self.responses = list(responses)
        self.sent: list[bytes] = []
        self.recv_count = 0
        self.on_recv = on_recv
        self.closed = False

    def send_bytes(self, data: bytes) -> None:
        self.sent.append(bytes(data))

    def recv_bytes(self) -> bytes:
        self.recv_count += 1
        if self.on_recv is not None:
            self.on_recv(self.recv_count)
        response = self.responses.pop(0)
        return pickle.dumps(response, protocol=pickle.HIGHEST_PROTOCOL)

    def close(self) -> None:
        self.closed = True


def test_request_and_tensorrt_compile_timeouts_are_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert lsp._REQUEST_TIMEOUT_S == 15.0
    assert lsp._TRT_COMPILE_TIMEOUT_S == 600.0

    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "tensorrt")
    client = lsp.LiveSwapProcess()
    assert client._request_timeout_s("warmup_hyperswap") == 600.0
    assert client._request_timeout_s("swap_realtime_roi") == 600.0
    remaining: list[float] = []

    def _capture(_count: int) -> None:
        assert client._deadline is not None
        remaining.append(client._deadline - time.monotonic())

    conn = _ScriptedConnection(
        [(True, {"providers": {}, "warm_ms": 1.0}), (True, (None, {})), (True, (None, {}))],
        on_recv=_capture,
    )

    def _start() -> _ScriptedConnection:
        client._conn = conn
        return conn

    monkeypatch.setattr(client, "_start", _start)
    # weights-only warmup does not prove TRT engine compile finished -> inference
    # still gets the 600s compile deadline, then normal frames get 15s.
    client._call("warmup_hyperswap", True)
    assert client._trt_compiled is False
    client._call("swap_realtime", np.zeros((4, 4, 3), np.uint8), True, None, None)
    assert client._trt_compiled is True
    client._call("swap_realtime", np.zeros((4, 4, 3), np.uint8), True, None, None)
    assert len(remaining) == 3
    assert remaining[0] > 500.0
    assert remaining[1] > 500.0
    assert 5.0 < remaining[2] <= 15.0

    # Non-TRT providers always use the normal request timeout.
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cpu")
    cpu_client = lsp.LiveSwapProcess()
    assert cpu_client._request_timeout_s("warmup_hyperswap") == 15.0
    assert cpu_client._request_timeout_s("swap_realtime") == 15.0


def test_tensorrt_compile_budget_resets_when_model_target_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path,
) -> None:
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "tensorrt")
    client = lsp.LiveSwapProcess()
    calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(client, "_call", lambda *args: calls.append(args) or None)
    donor = tmp_path / "donor.png"

    client.prepare_realtime(donor, "hyperswap", False, 1)
    client._trt_compiled = True
    client.prepare_realtime(donor, "hyperswap", False, 1)
    assert client._trt_compiled is True  # same generator keeps its cache

    client.prepare_realtime(donor, "hififace", False, 1)
    assert client._trt_compiled is False
    assert client._request_timeout_s("prepare_realtime") == lsp._TRT_COMPILE_TIMEOUT_S

    client._trt_compiled = True
    client.prepare_full(donor, "3d_shape", 1)
    assert client._trt_compiled is False
    assert client._request_timeout_s("prepare_full") == lsp._TRT_COMPILE_TIMEOUT_S
    assert [call[0] for call in calls] == ["prepare_realtime"] * 3 + ["prepare_full"]


def test_trt_warmup_heartbeat_status_updates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "tensorrt")
    monkeypatch.setattr(lsp, "_HEARTBEAT_INTERVAL_S", 0.02)
    entered = threading.Event()
    release = threading.Event()

    def _block(_count: int) -> None:
        entered.set()
        assert release.wait(5.0)

    conn = _ScriptedConnection(
        [(True, {"providers": {"hyperswap": ["TensorrtExecutionProvider"]}, "warm_ms": 5.0})],
        on_recv=_block,
    )
    client = lsp.LiveSwapProcess()

    def _start() -> _ScriptedConnection:
        client._conn = conn
        return conn

    monkeypatch.setattr(client, "_start", _start)
    result_box: list[object] = []
    error_box: list[BaseException] = []

    def _worker() -> None:
        try:
            result_box.append(client._call("warmup_hyperswap"))
        except BaseException as exc:  # noqa: BLE001 - captured for assertion
            error_box.append(exc)

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()
    try:
        assert entered.wait(2.0)
        snap: dict[str, object] = {}
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            snap = client.warm_status()
            if int(snap.get("heartbeat_count", 0)) >= 1:
                break
            time.sleep(0.01)
        assert snap["stage"] == "trt_compile"
        assert "TensorRT" in str(snap["progress"])
        assert snap["timeout_s"] == pytest.approx(lsp._TRT_COMPILE_TIMEOUT_S)
        assert int(snap["heartbeat_count"]) >= 1
        assert float(snap["heartbeat_at"]) > 0.0
    finally:
        release.set()
        worker.join(timeout=3.0)
    assert not error_box and len(result_box) == 1
    after = client.warm_status()
    assert after["progress"] == ""
    assert after["timeout_s"] == 0.0


def test_precompile_tensorrt_hook_uses_compile_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "tensorrt")
    client = lsp.LiveSwapProcess()
    calls: list[tuple[str, tuple[object, ...]]] = []

    def _fake_call(name: str, *args: object) -> dict[str, object]:
        calls.append((name, args))
        return {"providers": {"hyperswap": ["TensorrtExecutionProvider"]}}

    monkeypatch.setattr(client, "_call", _fake_call)
    donor = tmp_path / "donor.png"
    donor.write_bytes(b"fake")
    out = client.precompile_tensorrt_engines(donor)
    assert out["providers"]["hyperswap"] == ["TensorrtExecutionProvider"]
    assert calls == [("precompile_tensorrt", (donor,))]
    out2 = lsp.precompile_tensorrt_engines(client)
    assert out2["providers"]["hyperswap"] == ["TensorrtExecutionProvider"]
    assert calls[-1] == ("precompile_tensorrt", (None,))

    # Child-side precompile hook must not require TensorRT installed.
    from imageguard.evaluation import neural_swap as ns
    from imageguard.forensics.ml import ort_runtime

    monkeypatch.setattr(ns, "NeuralFaceSwapper", lambda **kwargs: object())
    monkeypatch.setattr(lsp, "_prime_hyper_kernel", lambda: None)
    monkeypatch.setattr(ort_runtime, "tensorrt_cache_dir", lambda: tmp_path)
    (tmp_path / "engine.bin").write_bytes(b"cached")
    models = lsp._LiveModels()
    try:
        result = models.precompile_tensorrt()
    finally:
        models.close()
    assert result["tensorrt_cache_dir"] == str(tmp_path)
    assert "engine.bin" in result["tensorrt_cache_files"]
    assert result["donor_prepared"] is False


# ---------------------------------------------------------------------------
# ort_runtime TensorRT provider entry + DLL dirs + OrtGpuIoRunner fallback
# ---------------------------------------------------------------------------


def test_tensorrt_provider_entry_enables_fp16_timing_cache_and_builder_opt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from imageguard.forensics.ml import ort_runtime

    monkeypatch.setattr(ort_runtime, "tensorrt_cache_dir", lambda: tmp_path)
    name, options = ort_runtime._tensorrt_provider_entry()
    assert name == "TensorrtExecutionProvider"
    assert options["trt_fp16_enable"] is True
    assert options["trt_engine_cache_enable"] is True
    assert options["trt_engine_cache_path"] == str(tmp_path)
    assert options["trt_timing_cache_enable"] is True
    assert options["trt_timing_cache_path"] == str(tmp_path)
    assert options["trt_builder_optimization_level"] == 3


@pytest.mark.parametrize("choice", ["tensorrt", "trt"])
@pytest.mark.parametrize("binding", ["0", "1"])
def test_explicit_trt_keeps_session_on_runtime_failure(monkeypatch, choice, binding):
    from imageguard.evaluation import neural_swap as ns

    attempts = []

    class Session:
        def __init__(self, path, sess_options, providers):
            self.retry = True

        def get_providers(self):
            return ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]

        def disable_fallback(self):
            self.retry = False

        def io_binding(self):
            attempts.append("bind")
            raise RuntimeError("synthetic binding failure")

        def run_with_iobinding(self, binding):
            pytest.fail("no binding was created")

        def run(self, names, feed):
            attempts.append("trt")
            if self.retry:
                attempts.append("replacement")
                return [feed["target"]]
            raise RuntimeError("synthetic provider failure")

    monkeypatch.setenv(ns.SWAP_PROVIDER_ENV, choice)
    monkeypatch.setenv("IMAGEGUARD_ORT_IO_BINDING", binding)
    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(InferenceSession=Session))
    monkeypatch.setattr(ns, "_ort_options", lambda *_: None)
    monkeypatch.setattr(ns, "_session_providers", lambda *_: [
        ("TensorrtExecutionProvider", {}), "CUDAExecutionProvider", "CPUExecutionProvider",
    ])
    session = ns._make_session("synthetic.onnx")
    with pytest.raises(RuntimeError, match="synthetic provider failure"):
        ns._session_run(session, {"target": np.ones(1, np.float32)})
    assert attempts == (["bind", "trt"] if binding == "1" else ["trt"])


def test_swap_cache_partitions_engine_and_timing_by_model_device_and_versions(monkeypatch, tmp_path):
    from imageguard.evaluation import neural_swap as ns
    from imageguard.forensics.ml import ort_runtime as runtime

    a, b = tmp_path / "a.onnx", tmp_path / "b.onnx"
    for path, data in ((a, b"first graph"), (b, b"second graph")):
        with path.open("xb") as file:
            file.write(data)
    entries = []

    class Session:
        def __init__(self, path, sess_options, providers):
            entries.append(providers[0][1])

        def disable_fallback(self):
            pass

        def get_providers(self):
            return ["TensorrtExecutionProvider"]

    fake_ort = types.SimpleNamespace(
        InferenceSession=Session,
        get_available_providers=lambda: ["TensorrtExecutionProvider", "CUDAExecutionProvider"],
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "tensorrt")
    monkeypatch.setattr(ns, "_preload_cuda_runtime", lambda *_: None)
    monkeypatch.setattr(ns, "_ort_options", lambda *_: None)
    monkeypatch.setattr(runtime, "tensorrt_cache_dir", lambda: tmp_path)

    def create(model, sm=86, ort="1.26.0", trt=101400):
        monkeypatch.setattr(runtime, "_trt_runtime_identity", lambda: (sm, ort, trt), raising=False)
        ns._make_session(model)
        cfg = entries[-1]
        assert cfg["trt_engine_cache_enable"] and cfg["trt_timing_cache_enable"]
        assert cfg["trt_engine_cache_path"] == cfg["trt_timing_cache_path"]
        path = Path(cfg["trt_engine_cache_path"])
        assert path.is_dir() and path.parent == tmp_path
        return path

    base = create(a)
    assert create(a) == base
    assert len({base, create(b), create(a, sm=89), create(a, ort="1.27.0"), create(a, trt=101401)}) == 5
    monkeypatch.setattr(runtime, "_trt_runtime_identity", lambda: None)
    ns._make_session(a)
    assert not entries[-1]["trt_engine_cache_enable"]
    assert not entries[-1]["trt_timing_cache_enable"]
    assert entries[-1]["trt_fp16_enable"]


def test_ort_dll_dirs_discover_tensorrt_libs_and_nvidia_without_import_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from imageguard.forensics.ml import ort_runtime

    site_packages = tmp_path / "site-packages"
    trt_dir = site_packages / "tensorrt_libs"
    cudnn_dir = site_packages / "nvidia" / "cudnn" / "bin"
    trt_dir.mkdir(parents=True)
    cudnn_dir.mkdir(parents=True)
    monkeypatch.delenv("IMAGEGUARD_CUDA_DLL_DIRS", raising=False)
    monkeypatch.setattr(sysconfig, "get_paths", lambda: {"purelib": str(site_packages)})
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "empty-prefix"))
    dirs = ort_runtime.ort_dll_search_dirs()
    assert str(trt_dir) in dirs
    assert str(cudnn_dir) in dirs

    # Absent tensorrt_libs/nvidia must return cleanly (no import error).
    empty = tmp_path / "empty-site"
    empty.mkdir()
    monkeypatch.setattr(sysconfig, "get_paths", lambda: {"purelib": str(empty)})
    dirs_empty = ort_runtime.ort_dll_search_dirs()
    assert isinstance(dirs_empty, list)
    assert str(trt_dir) not in dirs_empty


class _FakeOrtValue:
    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def numpy(self) -> np.ndarray:
        return self._array


class _FakeBinding:
    def __init__(self) -> None:
        self.inputs: dict[str, np.ndarray] = {}
        self.bound_outputs: list[tuple[str, str, int]] = []
        self.copied = False
        self._last_outputs: list[np.ndarray] = []

    def clear_binding_inputs(self) -> None:
        self.inputs.clear()

    def clear_binding_outputs(self) -> None:
        self.bound_outputs.clear()

    def bind_cpu_input(self, name: str, arr: np.ndarray) -> None:
        self.inputs[name] = arr

    def bind_output(self, name: str, device_type: str = "cpu", device_id: int = 0) -> None:
        self.bound_outputs.append((name, device_type, device_id))

    def copy_outputs_to_cpu(self) -> None:
        self.copied = True

    def get_outputs(self) -> list[_FakeOrtValue]:
        return [_FakeOrtValue(arr) for arr in self._last_outputs]


class _FakeSession:
    def __init__(
        self,
        providers: list[str],
        *,
        fail_mode: str | None = None,
    ) -> None:
        self.providers = providers
        self.fail_mode = fail_mode
        self.io_binding_calls = 0
        self.run_calls = 0
        self.binding = _FakeBinding()

    def get_providers(self) -> list[str]:
        return list(self.providers)

    def get_inputs(self) -> list[types.SimpleNamespace]:
        return [types.SimpleNamespace(name="target")]

    def get_outputs(self) -> list[types.SimpleNamespace]:
        return [types.SimpleNamespace(name="out")]

    def io_binding(self) -> _FakeBinding:
        self.io_binding_calls += 1
        if self.fail_mode == "io_binding":
            raise RuntimeError("io_binding unavailable")
        return self.binding

    def run_with_iobinding(self, binding: _FakeBinding) -> None:
        if self.fail_mode == "run":
            raise RuntimeError("run_with_iobinding failed")
        arr = next(iter(binding.inputs.values()))
        binding._last_outputs = [arr * 2.0]

    def run(
        self, output_names: list[str] | None, feed: dict[str, np.ndarray]
    ) -> list[np.ndarray]:
        self.run_calls += 1
        arr = next(iter(feed.values()))
        return [arr * 3.0]


def test_ort_gpu_io_runner_uses_iobinding_for_cuda_and_reuses_binding() -> None:
    from imageguard.forensics.ml.ort_runtime import OrtGpuIoRunner

    session = _FakeSession(["CUDAExecutionProvider", "CPUExecutionProvider"])
    runner = OrtGpuIoRunner(session)
    assert runner.iobinding_enabled is True
    inp = np.arange(6, dtype=np.float32).reshape(2, 3)
    out = runner.run({"target": inp})
    assert len(out) == 1
    np.testing.assert_array_equal(out[0], inp * 2.0)
    assert runner.last_used_iobinding is True
    assert session.io_binding_calls == 1
    assert session.run_calls == 0
    assert session.binding.bound_outputs == [("out", "cuda", 0)]
    assert session.binding.copied is True
    first_buffer = session.binding.inputs["target"]
    out2 = runner.run({"target": inp + 1.0})
    np.testing.assert_array_equal(out2[0], (inp + 1.0) * 2.0)
    assert session.io_binding_calls == 1
    assert session.binding.inputs["target"] is first_buffer
    assert session.run_calls == 0


def test_ort_session_error_is_not_retried_after_fallback(monkeypatch) -> None:
    from imageguard.evaluation import neural_swap as ns

    class BrokenSession(_FakeSession):
        def run(self, output_names, feed):
            self.run_calls += 1
            raise RuntimeError("invalid feed")

    monkeypatch.setenv("IMAGEGUARD_ORT_IO_BINDING", "1")
    monkeypatch.setattr(ns, "_IO_RUNNERS", {})
    session = BrokenSession(["CUDAExecutionProvider"], fail_mode="run")
    monkeypatch.setattr(ns, "_hyper_session_obj", session)
    with pytest.raises(RuntimeError, match="invalid feed"):
        ns._session_run(session, {"target": np.ones(1, dtype=np.float32)})
    assert session.run_calls == 1


def test_ort_unload_releases_unhashable_sessions(monkeypatch) -> None:
    from imageguard.evaluation import neural_swap as ns

    class UnhashableSession(_FakeSession):
        __hash__ = None

    monkeypatch.setenv("IMAGEGUARD_ORT_IO_BINDING", "1")
    monkeypatch.setattr(ns, "_IO_RUNNERS", {})
    monkeypatch.setattr(ns, "_IO_RUNNERS_FALLBACK", {})
    monkeypatch.setattr(ns, "_SESSION_GLOBALS", (("hyperswap", "_hyper_session_obj"),))
    session = UnhashableSession(["CUDAExecutionProvider"])
    monkeypatch.setattr(ns, "_hyper_session_obj", session)
    ns._session_run(session, {"target": np.ones(1, dtype=np.float32)})
    runner = ns._IO_RUNNERS_FALLBACK[id(session)][1]
    assert runner.iobinding_enabled
    ns.unload_swap_sessions()
    assert not runner.iobinding_enabled
    assert not ns._IO_RUNNERS_FALLBACK


def test_ort_delayed_frame_cannot_retain_session_after_unload(monkeypatch) -> None:
    import gc
    import weakref

    from imageguard.evaluation import neural_swap as ns

    monkeypatch.setenv("IMAGEGUARD_ORT_IO_BINDING", "1")
    monkeypatch.setattr(ns, "_IO_RUNNERS", weakref.WeakKeyDictionary())
    monkeypatch.setattr(ns, "_IO_RUNNERS_FALLBACK", {})
    monkeypatch.setattr(ns, "_SESSION_GLOBALS", (("hyperswap", "_hyper_session_obj"),))
    session = _FakeSession(["CUDAExecutionProvider"])
    monkeypatch.setattr(ns, "_hyper_session_obj", session)
    ref = weakref.ref(session)
    feed = {"target": np.ones(1, dtype=np.float32)}
    ns._session_run(session, feed)
    assert session in ns._IO_RUNNERS
    ns.unload_swap_sessions()
    # A worker obtained the session before unload but submits its frame later.
    ns._session_run(session, feed)
    del session
    gc.collect()
    assert ref() is None


def test_ort_consumes_one_download_per_frame(monkeypatch) -> None:
    from imageguard.forensics.ml.ort_runtime import OrtGpuIoRunner

    session = _FakeSession(["CUDAExecutionProvider"])
    binding = session.binding
    reads = []

    def download():
        reads.append("cpu")
        return [arr.copy() for arr in binding._last_outputs]

    def second_read():
        reads.append("extra")
        return [_FakeOrtValue(arr) for arr in binding._last_outputs]

    monkeypatch.setattr(binding, "copy_outputs_to_cpu", download)
    monkeypatch.setattr(binding, "get_outputs", second_read)
    runner = OrtGpuIoRunner(session)
    first = runner.run({"target": np.array([1], np.float32)})[0]
    second = runner.run({"target": np.array([4], np.float32)})[0]
    assert reads == ["cpu", "cpu"]
    assert session.run_calls == 0 and runner.last_used_iobinding
    np.testing.assert_array_equal(first, [2])
    np.testing.assert_array_equal(second, [8])


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("label_map", [False, True])
def test_ort_fixed_device_buffers_update_without_rebinding(monkeypatch, graph, label_map) -> None:
    from imageguard.forensics.ml.ort_runtime import OrtGpuIoRunner

    allocations = []

    class DeviceValue:
        @staticmethod
        def ortvalue_from_shape_and_type(shape, dtype, device_type, device_id):
            assert device_type == "cuda" and device_id == 0
            obj = DeviceValue()
            obj.data = np.empty(shape, dtype)
            allocations.append(obj)
            return obj

        def update_inplace(self, data):
            assert data.flags.c_contiguous
            np.copyto(self.data, data, casting="no")

    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(OrtValue=DeviceValue))
    session = _FakeSession(["CUDAExecutionProvider"])
    binding = session.binding
    buffers = {}
    binds = []

    def bind(name, value):
        buffers[name] = value
        binds.append(name)

    def infer(io):
        if label_map:
            buffers["out"].data[:] = (buffers["target"].data * 2).astype(np.uint8)
        else:
            np.multiply(buffers["target"].data, 2, out=buffers["out"].data)
        io._last_outputs = [buffers["out"].data]

    spec = types.SimpleNamespace(name="out", shape=[2, 3], type="tensor(uint8)" if label_map else "tensor(float)")
    monkeypatch.setattr(session, "get_outputs", lambda: [spec])
    monkeypatch.setattr(binding, "bind_ortvalue_input", bind, raising=False)
    monkeypatch.setattr(binding, "bind_ortvalue_output", bind, raising=False)
    monkeypatch.setattr(binding, "copy_outputs_to_cpu", lambda: [buffers["out"].data.copy()])
    monkeypatch.setattr(session, "run_with_iobinding", infer)
    runner = OrtGpuIoRunner(session, fixed_graph=graph)
    first = np.arange(6, dtype=np.float16 if label_map else np.float32).reshape(2, 3)
    a = runner.run({"target": first})[0]
    b = runner.run({"target": first[:, ::-1]})[0]
    assert a.dtype == b.dtype == (np.uint8 if label_map else np.float32)
    assert runner.last_used_iobinding and runner.fallback_count == 0
    assert len(allocations) == 2 and binds == ["target", "out"]
    np.testing.assert_array_equal(a, first * 2)
    np.testing.assert_array_equal(b, first[:, ::-1] * 2)
    if graph:
        # Even one rebind invalidates the device pointers recorded by CUDA.
        with pytest.raises(RuntimeError, match="signature"):
            runner.run({"target": first.T})
        assert len(allocations) == 2 and binds == ["target", "out"]
        with pytest.raises(RuntimeError):
            runner.run({"target": first})
        assert session.run_calls == 0
    runner.close()
    assert not runner.iobinding_enabled


@pytest.mark.parametrize("fail_mode", [None, "io_binding"])
def test_graph_never_runs_without_fixed_device_io(fail_mode):
    from imageguard.forensics.ml.ort_runtime import OrtGpuIoRunner

    session = _FakeSession(["CUDAExecutionProvider"], fail_mode=fail_mode)
    runner = OrtGpuIoRunner(session, fixed_graph=True)
    with pytest.raises(RuntimeError):
        runner.run({"target": np.ones((2, 3), dtype=np.float32)})
    assert not runner.iobinding_enabled
    assert not session.binding.inputs and session.run_calls == 0


def test_ort_binding_stays_exclusive_during_download(monkeypatch) -> None:
    from concurrent.futures import ThreadPoolExecutor

    from imageguard.forensics.ml.ort_runtime import OrtGpuIoRunner

    session = _FakeSession(["CUDAExecutionProvider"])
    runner = OrtGpuIoRunner(session)
    downloading, resume = threading.Event(), threading.Event()

    def download():
        downloading.set()
        assert resume.wait(5)
        return [session.binding._last_outputs[0].copy()]

    monkeypatch.setattr(session.binding, "copy_outputs_to_cpu", download)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(runner.run, {"target": np.array([4.0])})
        try:
            assert downloading.wait(5)
            assert runner._io_lock.locked()
            second = pool.submit(runner.run, {"target": np.array([9.0])})
        finally:
            resume.set()
        np.testing.assert_array_equal(first.result(timeout=5)[0], [8.0])
        np.testing.assert_array_equal(second.result(timeout=5)[0], [18.0])
    assert runner.last_used_iobinding and session.run_calls == 0


def test_ort_dynamic_output_is_not_bound_to_first_shape(monkeypatch) -> None:
    from imageguard.forensics.ml.ort_runtime import OrtGpuIoRunner

    session = _FakeSession(["CUDAExecutionProvider"])
    spec = types.SimpleNamespace(name="out", shape=["batch", 3], type="tensor(float)")
    monkeypatch.setattr(session, "get_outputs", lambda: [spec])
    monkeypatch.setattr(session.binding, "bind_ortvalue_input", pytest.fail, raising=False)
    monkeypatch.setattr(session.binding, "bind_ortvalue_output", pytest.fail, raising=False)
    runner = OrtGpuIoRunner(session)
    for n in (1, 4):
        x = np.arange(n * 3, dtype=np.float32).reshape(n, 3)
        np.testing.assert_array_equal(runner.run({"target": x})[0], x * 2)
        assert runner.last_used_iobinding


@pytest.mark.parametrize(
    "providers",
    [
        ["CPUExecutionProvider"],
        ["DmlExecutionProvider", "CPUExecutionProvider"],
        ["CoreMLExecutionProvider", "CPUExecutionProvider"],
    ],
)
def test_ort_gpu_io_runner_uses_normal_run_when_provider_not_gpu(
    providers: list[str],
) -> None:
    from imageguard.forensics.ml.ort_runtime import OrtGpuIoRunner

    session = _FakeSession(providers)
    runner = OrtGpuIoRunner(session)
    assert runner.iobinding_enabled is False
    inp = np.ones((2, 2), dtype=np.float32)
    out = runner.run({"target": inp})
    np.testing.assert_array_equal(out[0], inp * 3.0)
    assert runner.last_used_iobinding is False
    assert runner.fallback_count == 0
    assert session.io_binding_calls == 0
    assert session.run_calls == 1


@pytest.mark.parametrize("fail_mode", ["io_binding", "run"])
def test_ort_gpu_io_runner_falls_back_when_iobinding_raises(
    fail_mode: str,
) -> None:
    from imageguard.forensics.ml.ort_runtime import OrtGpuIoRunner

    session = _FakeSession(
        ["CUDAExecutionProvider", "CPUExecutionProvider"], fail_mode=fail_mode
    )
    runner = OrtGpuIoRunner(session)
    assert runner.iobinding_enabled is True
    inp = np.ones((2, 2), dtype=np.float32)
    out = runner.run({"target": inp})
    np.testing.assert_array_equal(out[0], inp * 3.0)
    assert runner.iobinding_enabled is False
    assert runner.last_used_iobinding is False
    assert runner.fallback_count == 1
    assert "RuntimeError" in runner.last_error
    assert session.run_calls == 1
    assert session.io_binding_calls == 1
    out2 = runner.run({"target": inp + 2.0})
    np.testing.assert_array_equal(out2[0], (inp + 2.0) * 3.0)
    assert runner.fallback_count == 1
    assert session.run_calls == 2
    assert session.io_binding_calls == 1
