"""W6 (12/2026): PoseDeltaGate — cổng lệch góc nhìn nguồn–hiện tại trước khi warp.

Bằng chứng đầu vào: data/live_benchmark/model-dispatch/capture-clock/
stream-replay/parts/yaw14 — texture hiển thị tạo từ khung cũ 4–12 khung, lệch
góc 13,3–35,2°, warp qua khoảng đó gập lưới vùng mày/má. Gate fail-closed
(held) thay vì paste méo, đúng policy plan 261210.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from imageguard.evaluation.face_mesh import MESH_CONTROL_POINTS
from imageguard.evaluation.tracker_compositor import (
    FaceTrackerCompositor,
    PoseDeltaGate,
    view_delta_deg,
)

_FRONTAL = (0.0, 0.0, 1.0)


def _view(yaw_deg: float) -> tuple[float, float, float]:
    rad = math.radians(yaw_deg)
    return (math.sin(rad), 0.0, math.cos(rad))


def test_view_delta_deg_basic() -> None:
    assert view_delta_deg(_FRONTAL, _FRONTAL) == pytest.approx(0.0)
    assert view_delta_deg((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)) == pytest.approx(90.0)
    # Vector không đơn vị vẫn được chuẩn hoá.
    assert view_delta_deg((2.0, 0.0, 0.0), (0.0, 0.0, 5.0)) == pytest.approx(90.0)
    assert view_delta_deg(_FRONTAL, _view(10.0)) == pytest.approx(10.0, abs=1e-6)
    assert view_delta_deg(_view(-25.0), _view(25.0)) == pytest.approx(50.0, abs=1e-6)


def test_view_delta_deg_invalid_inputs() -> None:
    assert view_delta_deg(None, _FRONTAL) is None
    assert view_delta_deg(_FRONTAL, None) is None
    assert view_delta_deg((0.0, 0.0, 0.0), _FRONTAL) is None
    assert view_delta_deg((float("nan"), 0.0, 1.0), _FRONTAL) is None
    assert view_delta_deg((1.0, 0.0), _FRONTAL) is None  # sai số chiều


def _mesh_fixture() -> np.ndarray:
    """Mesh 478 điểm với các mốc control hợp lệ (giống test mesh hiện hữu)."""
    mesh = np.zeros((478, 2), np.float32)
    indices = list(MESH_CONTROL_POINTS)
    mesh[indices] = np.array(
        [
            [78, 86], [106, 86], [93, 81], [92, 90], [150, 86], [178, 86], [163, 81],
            [163, 90], [128, 124], [128, 98], [114, 123], [142, 123], [103, 169],
            [153, 169], [128, 161], [128, 183], [128, 168], [128, 174], [110, 171],
            [146, 171], [116, 163], [140, 163], [116, 177], [140, 177], [128, 50],
            [70, 63], [186, 63], [59, 125], [197, 125], [72, 178], [184, 178],
            [128, 215],
        ],
        np.float32,
    )
    return mesh


def _compositor_with_texture(
    gate: PoseDeltaGate, *, source_view: tuple[float, float, float] | None = _FRONTAL
) -> tuple[FaceTrackerCompositor, np.ndarray, np.ndarray, np.ndarray]:
    """Dựng compositor đã cài một clean-crop texture kèm mesh/view nguồn."""
    size = 256
    frame = np.full((size, size, 3), 96, np.uint8)
    face = frame.copy()
    cv2.rectangle(face, (115, 169), (141, 174), (0, 0, 255), -1)
    mask = np.zeros((size, size), np.float32)
    cv2.ellipse(mask, (128, 130), (90, 100), 0, 0, 360, 1.0, -1)
    pts = np.array(
        [[85, 87], [171, 87], [128, 124], [103, 169], [153, 169]], np.float32
    )
    mesh = _mesh_fixture()
    comp = FaceTrackerCompositor(fade_seconds=0.0, pose_gate=gate)
    comp.update(
        frame,
        pts,
        face_crop=face,
        crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=mask,
        mesh_landmarks=mesh,
        mesh_view=source_view,
    )
    return comp, frame, pts, mesh


def test_pose_gate_holds_on_large_delta() -> None:
    comp, frame, pts, mesh = _compositor_with_texture(
        PoseDeltaGate(enabled=True, max_delta_deg=15.0)
    )
    out, state = comp.composite(
        frame, pts, mesh_landmarks=mesh, mesh_current=True, mesh_view=_view(30.0)
    )
    assert state == "held"
    assert comp.last_decision.get("reason") == "pose_delta"
    assert comp.last_decision.get("pose_delta_deg") == pytest.approx(30.0, abs=0.05)
    # Fail-closed: trả đúng khung đầu vào, không warp méo.
    np.testing.assert_array_equal(out, frame)
    assert comp.stats["held_back"] == 1


def test_pose_gate_allows_small_delta() -> None:
    comp, frame, pts, mesh = _compositor_with_texture(
        PoseDeltaGate(enabled=True, max_delta_deg=15.0)
    )
    _out, state = comp.composite(
        frame, pts, mesh_landmarks=mesh, mesh_current=True, mesh_view=_view(10.0)
    )
    assert state == "pasted"
    assert comp.last_decision.get("reason") != "pose_delta"
    # Vẫn ghi nhận độ lệch đo được để chẩn đoán.
    assert comp.last_decision.get("pose_delta_deg") == pytest.approx(10.0, abs=0.05)


def test_pose_gate_disabled_pastes_through() -> None:
    comp, frame, pts, mesh = _compositor_with_texture(
        PoseDeltaGate(enabled=False, max_delta_deg=15.0)
    )
    _out, state = comp.composite(
        frame, pts, mesh_landmarks=mesh, mesh_current=True, mesh_view=_view(30.0)
    )
    assert state == "pasted"
    assert comp.last_decision.get("reason") != "pose_delta"
    assert "pose_delta_deg" not in comp.last_decision


def test_pose_gate_ignores_missing_source_view() -> None:
    comp, frame, pts, mesh = _compositor_with_texture(
        PoseDeltaGate(enabled=True, max_delta_deg=15.0), source_view=None
    )
    _out, state = comp.composite(
        frame, pts, mesh_landmarks=mesh, mesh_current=True, mesh_view=_view(30.0)
    )
    assert state == "pasted"
    assert comp.last_decision.get("reason") != "pose_delta"


def test_pose_gate_requires_current_mesh() -> None:
    """mesh_current=False (mesh stale) không đủ cơ sở để gate — hành vi cũ."""
    comp, frame, pts, mesh = _compositor_with_texture(
        PoseDeltaGate(enabled=True, max_delta_deg=15.0)
    )
    _out, _state = comp.composite(
        frame, pts, mesh_landmarks=mesh, mesh_current=False, mesh_view=_view(30.0)
    )
    assert comp.last_decision.get("reason") != "pose_delta"
    assert "pose_delta_deg" not in comp.last_decision


def test_pose_gate_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IMAGEGUARD_LIVE_POSE_DELTA", raising=False)
    monkeypatch.delenv("IMAGEGUARD_LIVE_POSE_DELTA_DEG", raising=False)
    # Mặc định TẮT (opt-in): không đổi hành vi đã verify của surface motion.
    default = PoseDeltaGate.from_env()
    assert not default.enabled
    assert default.max_delta_deg == pytest.approx(15.0)

    monkeypatch.setenv("IMAGEGUARD_LIVE_POSE_DELTA", "1")
    enabled = PoseDeltaGate.from_env()
    assert enabled.enabled and enabled.max_delta_deg == pytest.approx(15.0)

    monkeypatch.setenv("IMAGEGUARD_LIVE_POSE_DELTA", "0")
    assert not PoseDeltaGate.from_env().enabled

    monkeypatch.setenv("IMAGEGUARD_LIVE_POSE_DELTA", "1")
    monkeypatch.setenv("IMAGEGUARD_LIVE_POSE_DELTA_DEG", "25")
    tuned = PoseDeltaGate.from_env()
    assert tuned.enabled and tuned.max_delta_deg == pytest.approx(25.0)

    monkeypatch.setenv("IMAGEGUARD_LIVE_POSE_DELTA_DEG", "khong-phai-so")
    fallback = PoseDeltaGate.from_env()
    assert fallback.enabled and fallback.max_delta_deg == pytest.approx(15.0)

    monkeypatch.setenv("IMAGEGUARD_LIVE_POSE_DELTA_DEG", "-5")
    assert not PoseDeltaGate.from_env().enabled
