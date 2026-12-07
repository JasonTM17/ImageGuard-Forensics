"""Unit tests cho ``imageguard.evaluation.expression_sync`` (Pillar 3 — ADR-048)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from imageguard.evaluation import expression_sync as mod


def _synth_pts68(*, mouth_open: float = 0.02, eye_open: float = 0.28) -> np.ndarray:
    """Tạo bộ 68 mốc iBUG tổng hợp trên khung 256×256 với độ mở mắt/miệng chỉ định."""
    pts = np.zeros((68, 2), dtype=np.float32)
    # Jaw 0..16
    for i in range(17):
        ang = np.pi * (0.1 + 0.8 * i / 16.0)
        pts[i] = [128.0 - 75.0 * np.cos(ang), 120.0 + 95.0 * np.sin(ang)]
    # Brows 17..26
    for i in range(5):
        pts[17 + i] = [72.0 + i * 9.0, 82.0 - 3.0 * np.sin(i * np.pi / 4.0)]
        pts[22 + i] = [148.0 + i * 9.0, 82.0 - 3.0 * np.sin(i * np.pi / 4.0)]
    # Nose 27..35
    for i in range(4):
        pts[27 + i] = [128.0, 96.0 + i * 11.0]
    for i in range(5):
        pts[31 + i] = [112.0 + i * 8.0, 142.0]
    # Left eye 36..41 (width = 28)
    ew = 28.0
    eh = ew * eye_open * 0.5
    pts[36] = [80.0, 104.0]
    pts[39] = [80.0 + ew, 104.0]
    pts[37] = [80.0 + 9.0, 104.0 - eh]
    pts[38] = [80.0 + 19.0, 104.0 - eh]
    pts[40] = [80.0 + 19.0, 104.0 + eh]
    pts[41] = [80.0 + 9.0, 104.0 + eh]
    # Right eye 42..47
    pts[42] = [148.0, 104.0]
    pts[45] = [148.0 + ew, 104.0]
    pts[43] = [148.0 + 9.0, 104.0 - eh]
    pts[44] = [148.0 + 19.0, 104.0 - eh]
    pts[46] = [148.0 + 19.0, 104.0 + eh]
    pts[47] = [148.0 + 9.0, 104.0 + eh]
    # Outer mouth 48..59
    mw = 52.0
    mh_out = max(6.0, mw * (mouth_open * 0.65 + 0.14))
    for k in range(12):
        ang = 2.0 * np.pi * k / 12.0 - np.pi
        pts[48 + k] = [128.0 + (mw * 0.5) * np.cos(ang), 178.0 + mh_out * np.sin(ang)]
    # Inner mouth 60..67 (width = 40)
    iw = 40.0
    ih = iw * mouth_open * 0.5
    pts[60] = [128.0 - iw * 0.5, 178.0]
    pts[64] = [128.0 + iw * 0.5, 178.0]
    pts[61] = [128.0 - 9.0, 178.0 - ih]
    pts[62] = [128.0, 178.0 - ih]
    pts[63] = [128.0 + 9.0, 178.0 - ih]
    pts[65] = [128.0 + 9.0, 178.0 + ih]
    pts[66] = [128.0, 178.0 + ih]
    pts[67] = [128.0 - 9.0, 178.0 + ih]
    return pts


def test_compute_ear_and_mar_68_accuracy() -> None:
    pts_closed = _synth_pts68(mouth_open=0.03, eye_open=0.30)
    pts_open = _synth_pts68(mouth_open=0.32, eye_open=0.10)
    assert mod.compute_ear_68(pts_closed) == pytest.approx(0.30, abs=0.01)
    assert mod.compute_ear_68(pts_open) == pytest.approx(0.10, abs=0.01)
    assert mod.compute_mar_68(pts_closed) == pytest.approx(0.03, abs=0.005)
    assert mod.compute_mar_68(pts_open) == pytest.approx(0.32, abs=0.005)
    # Invalid / short / NaN inputs return 0.0 safely
    assert mod.compute_mar_68(np.zeros((10, 2), np.float32)) == 0.0
    bad = pts_closed.copy()
    bad[61, 0] = np.nan
    assert mod.compute_mar_68(bad) == 0.0


def test_sync_mouth_expression_gated_skips_when_below_threshold() -> None:
    rng = np.random.default_rng(42)
    face = rng.integers(30, 210, (256, 256, 3), dtype=np.uint8)
    target = rng.integers(30, 210, (256, 256, 3), dtype=np.uint8)
    pts_t = _synth_pts68(mouth_open=0.04)
    pts_s = _synth_pts68(mouth_open=0.07)  # diff = 0.03 <= 0.08
    out, meta = mod.sync_mouth_expression_gated(
        face, target, pts_t, mar_thresh=0.08, pts68_swapped_crop=pts_s
    )
    assert meta["applied"] is False
    assert meta["reason"] == "below_mar_gate"
    np.testing.assert_array_equal(out, face)


def test_sync_mouth_expression_gated_warps_mouth_and_preserves_upper_face() -> None:
    rng = np.random.default_rng(99)
    face = rng.integers(40, 200, (256, 256, 3), dtype=np.uint8)
    # Vẽ dải răng trắng giả ở giữa miệng mở
    cv2.rectangle(face, (112, 171), (144, 185), (245, 245, 245), -1)
    target = np.full((256, 256, 3), 90, dtype=np.uint8)
    pts_t = _synth_pts68(mouth_open=0.02)
    pts_s = _synth_pts68(mouth_open=0.28)  # diff = 0.26 > 0.08
    out, meta = mod.sync_mouth_expression_gated(
        face, target, pts_t, mar_thresh=0.08, pts68_swapped_crop=pts_s
    )
    assert meta["applied"] is True
    assert meta["reason"] == "mar_gated_mouth_tps"
    assert meta["mar_after"] < meta["mar_swapped"]
    # Mắt và trán (y < 120) phải giữ nguyên từng bit (không làm lệch danh tính mắt/mũi)
    np.testing.assert_array_equal(out[:120, :], face[:120, :])
    # Vùng miệng (y=165..195, x=105..150) phải đã được warp/chỉnh sáng
    assert float(np.mean(np.abs(out[165:195, 105:150].astype(np.float32) - face[165:195, 105:150].astype(np.float32)))) > 5.0


def test_neutralize_donor_mouth_fallback_when_liveportrait_unavailable(monkeypatch) -> None:
    img = np.full((256, 256, 3), 120, dtype=np.uint8)
    pts_open = _synth_pts68(mouth_open=0.25)
    monkeypatch.setattr(
        mod,
        "detect_primary_face_details",
        lambda _bgr: ((40, 40, 176, 176), 0.98, pts_open[[36, 45, 30, 48, 54]]),
    )
    monkeypatch.setattr(mod, "refine_landmarks_68", lambda _b, _r, p5: (p5, pts_open))
    monkeypatch.setattr(mod, "liveportrait_neutralizer_available", lambda: False)
    out, meta = mod.neutralize_donor_mouth_liveportrait(img)
    assert meta["neutralized"] is False
    assert meta["reason"] == "liveportrait_unavailable"
    np.testing.assert_array_equal(out, img)


def test_neutralize_donor_mouth_skips_already_closed_donor(monkeypatch) -> None:
    img = np.full((256, 256, 3), 120, dtype=np.uint8)
    pts_closed = _synth_pts68(mouth_open=0.03)
    monkeypatch.setattr(
        mod,
        "detect_primary_face_details",
        lambda _bgr: ((40, 40, 176, 176), 0.98, pts_closed[[36, 45, 30, 48, 54]]),
    )
    monkeypatch.setattr(mod, "refine_landmarks_68", lambda _b, _r, p5: (p5, pts_closed))
    out, meta = mod.neutralize_donor_mouth_liveportrait(img, mar_thresh=0.10)
    assert meta["neutralized"] is False
    assert meta["reason"] == "already_closed"
    np.testing.assert_array_equal(out, img)
