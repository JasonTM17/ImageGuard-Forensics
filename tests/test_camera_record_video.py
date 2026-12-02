"""Tests quay clip ngắn từ camera (record_device_video) — mock, không mở phần cứng."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.ingest import camera as camera_mod


class _FakeCapture:
    def __init__(self, frame: np.ndarray, *, opened: bool = True) -> None:
        self.released = False
        self.reads = 0
        self._frame = frame
        self._opened = opened

    def isOpened(self) -> bool:
        return self._opened

    def set(self, *_args) -> bool:  # recorder probe resolution — no-op cho fake
        return True

    def get(self, *_args) -> float:
        return 0.0

    def read(self):
        self.reads += 1
        return True, self._frame.copy()

    def release(self) -> None:
        self.released = True


def _install_fake(monkeypatch, frame: np.ndarray, opened: bool = True) -> _FakeCapture:
    fake = _FakeCapture(frame, opened=opened)
    monkeypatch.setattr(camera_mod, "_open_capture", lambda _idx: fake)
    return fake


def test_record_device_video_writes_readable_mp4(tmp_path: Path, monkeypatch) -> None:
    rng = np.random.default_rng(7)
    frame = rng.integers(40, 200, (120, 160, 3), dtype=np.uint8)
    fake = _install_fake(monkeypatch, frame)

    out = tmp_path / "clip.mp4"
    path = camera_mod.record_device_video(
        0, out, duration_s=0.4, fps=10.0, warmup_frames=1,
    )
    assert path == out and path.is_file() and path.stat().st_size > 0
    assert fake.released is True

    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened()
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    assert count >= 2  # tối thiểu 0,5 giây dữ liệu


def test_record_device_video_downscales_to_max_side(tmp_path: Path, monkeypatch) -> None:
    frame = np.full((480, 640, 3), 128, np.uint8)
    _install_fake(monkeypatch, frame)
    out = tmp_path / "small.mp4"
    camera_mod.record_device_video(
        0, out, duration_s=0.3, fps=10.0, warmup_frames=1, max_side=320,
    )
    cap = cv2.VideoCapture(str(out))
    ok, first = cap.read()
    cap.release()
    assert ok and first is not None
    assert max(first.shape[:2]) == 320


def test_record_device_video_rejects_bad_arguments(tmp_path: Path, monkeypatch) -> None:
    frame = np.full((64, 64, 3), 100, np.uint8)
    _install_fake(monkeypatch, frame)
    with pytest.raises(ValueError, match="duration_s"):
        camera_mod.record_device_video(0, tmp_path / "x.mp4", duration_s=0.0)
    with pytest.raises(ValueError, match="fps"):
        camera_mod.record_device_video(0, tmp_path / "x.mp4", fps=0.0)
    with pytest.raises(ValueError, match="max_side"):
        camera_mod.record_device_video(0, tmp_path / "x.mp4", max_side=32)


def test_record_device_video_camera_not_opened(tmp_path: Path, monkeypatch) -> None:
    frame = np.full((64, 64, 3), 100, np.uint8)
    _install_fake(monkeypatch, frame, opened=False)
    with pytest.raises(RuntimeError, match="Không mở được"):
        camera_mod.record_device_video(0, tmp_path / "x.mp4", duration_s=0.3)
