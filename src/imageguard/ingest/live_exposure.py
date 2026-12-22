"""Temporary 720p Studio exposure for the measured DirectShow USB camera."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, ClassVar

import cv2

_LOG = logging.getLogger(__name__)


def _usb_auto_exposure(index: int) -> bool:
    """Do not infer automatic exposure from OpenCV's ambiguous -1 readback."""
    from ctypes import POINTER, byref, c_long, c_ulong, c_void_p

    from comtypes import (
        CLSCTX_INPROC_SERVER,
        COMMETHOD,
        GUID,
        HRESULT,
        CoCreateInstance,
        IUnknown,
    )
    from cv2_enumerate_cameras import enumerate_cameras

    device = next((d for d in enumerate_cameras(cv2.CAP_DSHOW) if d.index == index), None)
    if index < 0 or not device or (device.vid, device.pid) != (0x4C4A, 0x4A55):
        return False

    # Only the read side of IAMCameraControl is needed. All writes go
    # through the already-open capture rather than a second device handle.
    class CameraControl(IUnknown):
        _iid_ = GUID("{C6E13370-30AC-11D0-A18C-00A0C9118956}")
        _methods_: ClassVar = [
            COMMETHOD([], HRESULT, "unusedRange"), COMMETHOD([], HRESULT, "unusedSet"),
            COMMETHOD([], HRESULT, "Get", (["in"], c_long, "property_id"),
                      (["out"], POINTER(c_long), "value"), (["out"], POINTER(c_long), "flags")),
        ]

    class Moniker(IUnknown):
        _iid_ = GUID("{0000000F-0000-0000-C000-000000000046}")
        # IMoniker inherits the five IPersistStream slots after IUnknown.
        _methods_ = [COMMETHOD([], HRESULT, f"unused{i}") for i in range(5)] + [
            COMMETHOD([], HRESULT, "BindToObject", (["in"], c_void_p, "context"),
                      (["in"], c_void_p, "left"), (["in"], POINTER(GUID), "iid"),
                      (["out"], POINTER(POINTER(IUnknown)), "obj")),
        ]

    class Monikers(IUnknown):
        _iid_ = GUID("{00000102-0000-0000-C000-000000000046}")
        _methods_: ClassVar = [
            COMMETHOD([], HRESULT, "Next", (["in"], c_ulong, "count"),
                      (["out"], POINTER(POINTER(Moniker)), "item"), (["out"], POINTER(c_ulong), "n")),
        ]

    class Devices(IUnknown):
        _iid_ = GUID("{29840822-5B84-11D0-BD3B-00A0C911CE86}")
        _methods_: ClassVar = [
            COMMETHOD([], HRESULT, "CreateClassEnumerator", (["in"], POINTER(GUID), "category"),
                      (["out"], POINTER(POINTER(Monikers)), "items"), (["in"], c_ulong, "flags")),
        ]

    devices = CoCreateInstance(
        GUID("{62BE5D10-60EB-11D0-BD3B-00A0C911CE86}"), interface=Devices, clsctx=CLSCTX_INPROC_SERVER,
    )
    items = devices.CreateClassEnumerator(byref(GUID("{860BB310-5D01-11D0-BD3B-00A0C911CE86}")), 0)
    for _ in range(index + 1):
        item, count = items.Next(1)
        if count != 1:
            return False
    camera = item.BindToObject(None, None, byref(IUnknown._iid_))
    # CameraControl_Exposure=4, CameraControl_Flags_Auto=1.
    return camera.QueryInterface(CameraControl).Get(4) == (-7, 1)


@contextmanager
def fast_usb_exposure(cap: Any, index: int) -> Iterator[None]:
    """Bound the change to the reader lifetime. Leave other cameras and manual modes alone."""
    enabled = False
    try:
        enabled = (
            os.getenv("IMAGEGUARD_LIVE_USB_EXPOSURE", "1") == "1"
            and cap.get(cv2.CAP_PROP_BACKEND) == cv2.CAP_DSHOW
            and cap.get(cv2.CAP_PROP_FRAME_WIDTH) == 1280
            and cap.get(cv2.CAP_PROP_FRAME_HEIGHT) == 720
            and cap.get(cv2.CAP_PROP_EXPOSURE) == -7
            and _usb_auto_exposure(index)
        )
        if enabled:
            # On this device 0 gives ~26 distinct frames/s at normal desk
            # brightness. Negative values produced severely underexposed faces.
            cap.set(cv2.CAP_PROP_EXPOSURE, 0)
    except Exception:  # noqa: BLE001 - camera bindings have backend-specific exception types
        _LOG.debug("Fast exposure unavailable", exc_info=True)
    try:
        yield
    finally:
        if enabled:
            for prop, value in ((cv2.CAP_PROP_EXPOSURE, -7), (cv2.CAP_PROP_AUTO_EXPOSURE, 1)):
                try:
                    if not cap.set(prop, value):
                        _LOG.warning("Camera did not restore exposure property %s", prop)
                except (OSError, RuntimeError, cv2.error):
                    _LOG.warning("Camera disconnected during exposure reset")
