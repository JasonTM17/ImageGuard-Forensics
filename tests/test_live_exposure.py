"""Fast Studio exposure must be temporary and specific to the tested camera."""

import cv2
import pytest

from imageguard.ingest import live_exposure as le


class Camera:
    def __init__(self):
        self.settings = []
        self.exposure = -7

    def get(self, prop):
        return {cv2.CAP_PROP_BACKEND: cv2.CAP_DSHOW, cv2.CAP_PROP_EXPOSURE: self.exposure,
                cv2.CAP_PROP_FRAME_WIDTH: 1280, cv2.CAP_PROP_FRAME_HEIGHT: 720}[prop]

    def set(self, prop, value):
        self.settings.append((prop, value))
        if prop == cv2.CAP_PROP_EXPOSURE:
            self.exposure = value
        return True


@pytest.mark.parametrize("mode", ["auto", "manual", "unknown", "failed_read"])
def test_live_exposure_is_scoped(monkeypatch, mode):
    cap = Camera()
    monkeypatch.setattr(le, "_usb_auto_exposure", lambda idx: idx == 1 and mode in {"auto", "failed_read"})
    with le.fast_usb_exposure(cap, 0):
        assert not cap.settings
    with pytest.raises(RuntimeError), le.fast_usb_exposure(cap, 1):
        if mode == "failed_read":
            assert cap.exposure == 0
            raise RuntimeError("camera disconnected")
        assert cap.exposure == (0 if mode == "auto" else -7)
        raise RuntimeError("stop")
    if mode in {"manual", "unknown"}:
        assert not cap.settings
    else:
        assert cap.settings == [
            (cv2.CAP_PROP_EXPOSURE, 0), (cv2.CAP_PROP_EXPOSURE, -7), (cv2.CAP_PROP_AUTO_EXPOSURE, 1),
        ]


def test_unsupported_driver_does_not_change_exposure(monkeypatch):
    cap = Camera()
    cap.get = lambda prop: cv2.CAP_MSMF
    monkeypatch.setattr(le, "_usb_auto_exposure", lambda idx: pytest.fail("wrong backend"))
    with le.fast_usb_exposure(cap, 1):
        assert not cap.settings
