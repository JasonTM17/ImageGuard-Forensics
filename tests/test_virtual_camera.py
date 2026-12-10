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
        assert created[0].closed is True
        assert dlg._vcam is None
    finally:
        dlg.close()
