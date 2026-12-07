"""Test chọn nguồn camera live: lưu lựa chọn, fallback, nhãn, mở/đọc thiết bị thật.

Test phần cứng tự SKIP khi máy không có camera (CI/headless không camera).
"""

from __future__ import annotations

import pytest

from imageguard.ui.widgets.camera_utils import (
    format_camera_label,
    load_preferred_camera,
    resolve_camera_index,
    save_preferred_camera,
)


def test_resolve_prefers_saved_when_available() -> None:
    assert resolve_camera_index(1, [0, 1, 2]) == (1, False)


def test_resolve_falls_back_when_saved_missing() -> None:
    chosen, fell = resolve_camera_index(1, [0, 2])
    assert chosen == 0 and fell is True


def test_resolve_empty_available() -> None:
    chosen, fell = resolve_camera_index(3, [])
    assert chosen == 3 and fell is True


def test_preferred_camera_roundtrip() -> None:
    save_preferred_camera(1)
    assert load_preferred_camera(0) == 1
    save_preferred_camera(0)
    assert load_preferred_camera(9) == 0


def test_format_label_uses_device_name() -> None:
    assert format_camera_label(1, ["Integrated Webcam", "USB Camera"]) == "[1] USB Camera"
    assert format_camera_label(5, ["a"]) == "[5] Camera #5"


def _opened_indices() -> list[int]:
    from imageguard.ingest.camera import probe_camera_details

    return [p.index for p in probe_camera_details(max_index=3, warmup_frames=2) if p.opened]


def test_real_cameras_open_and_read() -> None:
    idxs = _opened_indices()
    if not idxs:
        pytest.skip("không có camera khả dụng trên máy này")
    from imageguard.ingest.camera import _read_frame_from_device

    for idx in idxs[:2]:
        frame = _read_frame_from_device(idx, warmup_frames=2)
        assert frame is not None and frame.ndim == 3 and frame.shape[2] == 3


def test_switch_between_cameras_no_hang() -> None:
    idxs = _opened_indices()
    if len(idxs) < 2:
        pytest.skip("cần >=2 camera để test chuyển nguồn")
    import threading

    from imageguard.ingest.camera import _read_frame_from_device

    result = {}

    def _work() -> None:
        a = _read_frame_from_device(idxs[0], warmup_frames=1)
        b = _read_frame_from_device(idxs[1], warmup_frames=1)
        result["ok"] = a is not None and b is not None

    t = threading.Thread(target=_work, daemon=True)
    t.start()
    t.join(timeout=30)
    assert not t.is_alive(), "chuyển nguồn camera bị treo"
    assert result.get("ok") is True
