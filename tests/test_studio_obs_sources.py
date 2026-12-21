"""Windows Studio must enumerate and open the same DirectShow device."""

import sys
from types import SimpleNamespace

import pytest

from imageguard.ui.widgets import camera_utils as utils
from imageguard.ui.widgets import live_demo_dialog as live

NAMES = ["Integrated Webcam", "USB Camera", "OBS Virtual Camera"]


def test_studio_uses_directshow_indices_instead_of_appending_to_qt(monkeypatch):
    monkeypatch.setattr(utils, "friendly_camera_names", lambda: NAMES[:2])
    monkeypatch.setattr(utils, "_directshow_camera_names", lambda: [NAMES[2], *NAMES[:2]])
    assert live.friendly_camera_names() == [NAMES[2], *NAMES[:2]]
    monkeypatch.setattr(utils, "_directshow_camera_names", list)
    assert live.friendly_camera_names() == NAMES[:2]


@pytest.fixture
def studio(qtbot, monkeypatch, tmp_path):
    from imageguard.ui.app import build_services

    monkeypatch.setattr(live, "friendly_camera_names", lambda: NAMES.copy())
    monkeypatch.setattr(live, "load_preferred_camera", lambda _: 1)
    monkeypatch.setattr(live, "save_preferred_camera", lambda _: None)
    monkeypatch.setattr(live.LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda self: None)
    service, _ = build_services(db_path=tmp_path / "studio.db", artifacts_root=tmp_path / "art")
    dlg = live.LiveDemoStudioDialog(service, out_dir=tmp_path)
    qtbot.addWidget(dlg)
    yield dlg
    dlg.close()


@pytest.mark.parametrize("obs_open", [True, False])
def test_obs_remains_available_after_scan_and_cannot_feed_itself(studio, obs_open):
    dlg = studio
    dlg._apply_probe_details([
        SimpleNamespace(index=i, opened=i != 2 or obs_open, has_signal=False) for i in range(3)
    ])
    assert dlg.cmb_camera.count() == 3
    assert "OBS Virtual Camera" in dlg.cmb_camera.itemText(dlg.cmb_camera.findData(2))
    assert dlg._current_camera_index() == 1 and dlg._selected_pair() == (1, 0)
    dlg.chk_virtual_cam.setChecked(True)
    assert dlg.chk_virtual_cam.isChecked()
    dlg.cmb_camera.setCurrentIndex(dlg.cmb_camera.findData(2))
    assert not dlg.chk_virtual_cam.isChecked()
    assert dlg.cmb_secondary.currentData() is None
    dlg.chk_virtual_cam.setChecked(True)
    assert not dlg.chk_virtual_cam.isChecked() and dlg._vcam is None
    dlg.cmb_camera.setCurrentIndex(dlg.cmb_camera.findData(1))
    dlg.chk_virtual_cam.setChecked(True)
    assert dlg.chk_virtual_cam.isChecked()


def test_manual_obs_source_refuses_a_reassigned_index(studio, monkeypatch):
    studio.cmb_camera.setCurrentIndex(2)
    monkeypatch.setattr(live, "friendly_camera_names", lambda: [*NAMES[:2], "USB B"])
    monkeypatch.setattr(live, "_open_capture", lambda _: pytest.fail("wrong camera"))
    studio.start_live_preview()
    assert not studio._live_running.is_set()
    assert "Dò thiết bị" in studio.lbl_err.text()


@pytest.mark.skipif(sys.platform != "win32", reason="DirectShow")
def test_obs_input_never_opens_another_backend_when_unavailable(studio, monkeypatch, qtbot):
    calls = []

    def unavailable(*args):
        calls.append(args)
        return SimpleNamespace(isOpened=lambda: False, release=lambda: None)

    studio.cmb_camera.setCurrentIndex(2)
    monkeypatch.setattr(live.cv2, "VideoCapture", unavailable)
    monkeypatch.setattr(studio, "_det_worker", lambda *_: None)
    studio.start_live_preview()
    qtbot.waitUntil(lambda: bool(calls) and not studio._live_running.is_set(), timeout=5000)
    assert calls == [(2, live.cv2.CAP_DSHOW)]
    assert studio._vcam is None
