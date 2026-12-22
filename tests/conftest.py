"""Shared fixtures — ảnh test sinh bằng cv2.imencode (không cần file vật lý thật
cho valid case) + tmp_path cho edge cases."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.core.config import load_thresholds


@pytest.fixture(autouse=True)
def _isolate_qt_camera_preferences(monkeypatch, tmp_path: Path):
    """Không đọc/ghi registry/QSettings thật hoặc rò rỉ biến môi trường giữa test."""
    try:
        from PySide6.QtCore import QSettings
    except ImportError:
        yield
        return
    from imageguard.ui.widgets import camera_utils

    settings = QSettings(
        str(tmp_path / "camera_preferences.ini"), QSettings.Format.IniFormat
    )
    monkeypatch.setattr(camera_utils, "_settings", lambda: settings)
    for key in ("IMAGEGUARD_LIVE_3D_PIPELINE", "IMAGEGUARD_SWAP_PROVIDER"):
        if key in os.environ:
            monkeypatch.setenv(key, os.environ[key])
        else:
            monkeypatch.delenv(key, raising=False)
    # Native MediaPipe construction is serialized and can outlive a test's
    # dialog; keep unit tests off that background thread unless a test opts in.
    monkeypatch.setenv("IMAGEGUARD_DISABLE_MESH_PREWARM", "1")
    yield


@pytest.fixture()
def ts():
    return load_thresholds()


@pytest.fixture()
def valid_png(tmp_path: Path) -> Path:
    img = np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8)
    p = tmp_path / "ảnh_test.png"  # unicode path — Windows hay gãy đây
    # cv2.imwrite fail âm thầm với unicode path trên Windows → imencode + write.
    p.write_bytes(cv2.imencode(".png", img)[1].tobytes())
    return p


@pytest.fixture()
def valid_jpg(tmp_path: Path) -> Path:
    img = np.random.default_rng(1).integers(0, 255, (300, 200, 3), dtype=np.uint8)
    p = tmp_path / "photo.jpg"
    cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return p
