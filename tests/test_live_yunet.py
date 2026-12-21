"""The optional live YuNet graph may refresh one target, never pick a new one."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from imageguard.evaluation import live_yunet as live

BOX = (480, 160, 320, 320)


def _heads():
    outputs = [
        np.zeros((1, n, channels), np.float32)
        for channels in (1, 1, 4, 10) for n in (3840, 960, 240)
    ]
    pos = 10 * 40 + 20
    outputs[1][0, pos] = outputs[4][0, pos] = 0.94
    outputs[7][0, pos, 2:] = np.log(10)
    outputs[10][0, pos] = (2, -2, -2, -2, 0, 0, 1, 2, -1, 2)
    return outputs


def test_yunet_restores_frame_coordinates_and_keypoint_order():
    box, score, landmarks = live._decode(_heads())
    assert box == BOX and score == pytest.approx(0.94)
    assert landmarks.dtype == np.float64
    np.testing.assert_array_equal(
        landmarks, [[576, 256], [704, 256], [640, 320], [608, 384], [672, 384]]
    )


@pytest.mark.parametrize("offset", [np.finfo(np.float32).max, -100.0, 32.0])
def test_finite_offset_cannot_overflow_or_move_keypoint_off_camera(offset):
    outputs = _heads()
    outputs[10][0, 420, 0] = offset
    assert live._decode(outputs) is None


@pytest.mark.parametrize("case", ["tie", "other", "none", "low", "nan", "round", "tiny", "shape"])
def test_uncertain_head_defers_to_original_detector(case):
    outputs = _heads()
    index = 420
    if case in {"tie", "other"}:
        other = index + (1 if case == "tie" else 15)
        outputs[1][0, other] = outputs[4][0, other] = 0.9399 if case == "tie" else 0.598
        outputs[7][0, other] = outputs[7][0, index]
    elif case in {"none", "low"}:
        outputs[1][0, index] = outputs[4][0, index] = 0 if case == "none" else 0.601
    elif case == "nan":
        outputs[10][0, index, 2] = np.nan
    elif case == "round":
        outputs[7][0, index, 0] = 0.49 / 32
    elif case == "tiny":
        outputs[7][0, index, 2:] = np.log(0.5)
    else:
        outputs[2] = outputs[2][:, :-1]
    assert live._decode(outputs) is None


def test_graph_disabled_by_default_and_verifies_pinned_bytes(monkeypatch):
    reads = []
    path = SimpleNamespace(read_bytes=lambda: reads.append(1) or b"unexpected")
    monkeypatch.setattr(live.fd, "YUNET_MODEL_PATH", path)
    monkeypatch.setattr(live.fd, "YUNET_MODEL_BYTES", 10)
    monkeypatch.setattr(live.fd, "YUNET_MODEL_SHA256", hashlib.sha256(b"not-a-file").hexdigest())
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cuda")
    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v2")
    monkeypatch.delenv("IMAGEGUARD_LIVE_YUNET_CUDA", raising=False)
    assert live.StudioYuNet.open() is None and not reads
    monkeypatch.setenv("IMAGEGUARD_LIVE_YUNET_CUDA", "1")
    assert live.StudioYuNet.open() is None and reads == [1]


@pytest.mark.parametrize("fault", ["switch", "bindings", "run"])
def test_graph_retires_after_fault_and_never_seeds(monkeypatch, fault):
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cuda")
    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v2")
    monkeypatch.setenv("IMAGEGUARD_LIVE_YUNET_CUDA", "1")
    calls = []
    closed = []

    def run(feed):
        blob = feed["input"]
        assert blob.shape == (1, 3, 384, 640)
        assert not blob[:, :, 360:].any()
        calls.append(tuple(blob[0, :, 12, 12]))
        if len(calls) == 3:
            if fault == "switch":
                monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cpu")
            if fault == "bindings":
                runner.last_used_iobinding = False
            if fault == "run":
                raise RuntimeError("capture failed")
        return _heads()

    runner = SimpleNamespace(last_used_iobinding=True, run=run, close=lambda: closed.append(1))
    monkeypatch.setattr(live, "_open_graph", lambda: runner)
    detector = live.StudioYuNet.open()
    frame = np.full((720, 1280, 3), [12, 32, 104], np.uint8)
    assert detector is not None
    assert detector.refresh(frame, None) is None
    assert detector.refresh(frame[::2], BOX) is None
    assert detector.refresh(frame.astype(np.float32), BOX) is None
    assert len(calls) == 1
    assert detector.refresh(frame, BOX)[0] == BOX
    assert calls[-1] == (12, 32, 104)
    assert detector.refresh(frame, BOX) is None
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cuda")
    assert detector.refresh(frame, BOX) is None
    detector.close()
    assert len(calls) == 3 and closed == [1]


def test_valid_head_cannot_switch_subject(monkeypatch):
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cuda")
    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v2")
    monkeypatch.setenv("IMAGEGUARD_LIVE_YUNET_CUDA", "1")
    runner = SimpleNamespace(last_used_iobinding=True, run=lambda _: _heads(), close=lambda: None)
    monkeypatch.setattr(live, "_open_graph", lambda: runner)
    detector = live.StudioYuNet.open()
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert detector.refresh(frame, (30, 160, 320, 320)) is None
    detector.close()
