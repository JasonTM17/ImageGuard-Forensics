"""Regression checks for the offline Studio measurement path."""

import numpy as np
import pytest


def test_replay_does_not_substitute_zero_for_unobserved_geometry():
    from tools.facefit_probe import Sample

    sample = Sample(7, np.zeros((24, 32, 3), np.uint8))
    assert sample.warp_audit() is None
    y, x = np.mgrid[:8, :9].astype(np.float32)
    sample.uv = (x, y)
    sample.grid_alpha = np.ones_like(x)
    assert sample.warp_audit()["folded_pixels"] == 0
    sample.uv = (-x, y)
    sample.grid_alpha[0, :] = 0.05
    assert sample.warp_audit()["folded_pixels"] == 63
    sample.grid_alpha = np.ones((12, 12))
    assert sample.warp_audit() is None


def test_roll_protected_gaze_ignores_closed_or_absent_iris():
    from imageguard.evaluation.face_mesh import EYE_CONTOURS, IRIS_CENTERS
    from tools.facefit_replay import gaze_vector

    mesh = np.zeros((478, 2), np.float32)
    assert gaze_vector(mesh) is None
    t = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    mesh[list(EYE_CONTOURS[0])] = np.column_stack((16 - np.cos(t) * 8, 10 + np.sin(t) * 3))
    mesh[IRIS_CENTERS[0]] = (18, 11)
    original = gaze_vector(mesh)
    assert original is not None
    np.testing.assert_allclose(gaze_vector(mesh @ np.array([[0., 1.], [-1., 0.]])), original)
    assert gaze_vector(mesh[:468]) is None


def test_ages_use_original_capture_and_missing_rows_are_explicit():
    from tools.facefit_replay import telemetry

    case = {
        "first_swaps": [
            {"crop_gap_frames": 3, "fit_points": None},
            {"crop_gap_frames": None, "fit_points": None},
        ],
        "capture_to_pasted_ms": {"p95": 44.0},
        "crop_capture_to_pasted_ms": {"p95": 144.0, "n": 1},
        "pasted_unique_fps": 18.0, "fresh_crop_fps": 9.0, "captured": 4,
    }
    result = telemetry(case, [])
    assert result["texture_age_p95_ms"] == 144.0
    assert result["seq_gap_p95"] == 3.0 and result["gap_samples"] == 1
    assert result["vram_peak_mib"] is None
    assert result["temporal_flicker_hf"] is None
    assert result["fps_unique_pasted"] == 18.0
    assert result["fresh_crop_fps"] == 9.0
    assert result["capture_to_present_p95_ms"] == pytest.approx(44)


def test_audit_uses_the_displayed_render_and_excludes_foreground_only():
    import cv2

    from imageguard.evaluation import tracker_compositor as tc
    from imageguard.evaluation.live_eyewear import _RimLayer
    from tools.facefit_probe import Probe

    probe = Probe()
    camera = np.zeros((18, 24, 3), np.uint8)
    y, x = np.mgrid[:8, :9].astype(np.float32)
    area = np.s_[4:12, 6:15]
    for direction in (1, -1):
        output = camera.copy()
        with probe.observe(3, 8, camera, None, None):
            face = tc.cv2.remap(camera, direction * x, y, cv2.INTER_CUBIC)
            mask = np.ones_like(x)
            tc._apply_layers(mask, (_RimLayer(2, 1, np.zeros((1, 3), np.float32)),))
            tc.cv2.blendLinear(face, camera[area], mask, 1 - mask, dst=output[area])
            probe.finish(((output, None, True), {"rim_only": True}))
        assert tc.cv2 is cv2
    probe.publish(3, output.copy(), 1.0)
    assert not probe.samples
    probe.publish(3, output, 3.0)
    probe.publish(3, output, 4.0)
    assert len(probe.samples) == 1
    sample = probe.samples[0]
    assert sample.warp_audit()["folded_pixels"] == 69
    assert sample.occluded.sum() == 3 and sample.occluded[5, 8]
    assert sample.alpha[4, 6] == 1 and sample.alpha[0, 0] == 0


def test_gaze_cannot_match_different_visible_eyes():
    from imageguard.evaluation.face_mesh import EYE_CONTOURS, IRIS_CENTERS
    from tools.facefit_replay import _expressions

    a = np.zeros((478, 2), np.float32)
    t = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    for i, eye in enumerate(EYE_CONTOURS):
        a[list(eye)] = np.column_stack((16 + 20 * i - np.cos(t) * 8, 10 + np.sin(t) * 3))
    b = a.copy()
    a[IRIS_CENTERS[0]] = (18, 11)
    b[IRIS_CENTERS[1]] = (38, 11)
    result = _expressions([(a, b)])
    assert result["gaze_samples"] == 0 and result["gaze_error_deg"] is None


def test_post_compose_hand_is_excluded_only_for_the_published_image():
    from types import SimpleNamespace

    import cv2

    from imageguard.evaluation import tracker_compositor as tc
    from imageguard.ui.widgets import live_demo_dialog as live
    from tools.facefit_probe import Probe

    probe = Probe()
    raw = np.zeros((20, 24, 3), np.uint8)
    output = raw.copy()
    y, x = np.mgrid[:8, :9].astype(np.float32)
    region = np.s_[4:12, 6:15]
    preserve = live.preserve_hand
    probe.watch(None)
    try:
        with probe.observe(7, 8, raw, None, None):
            face = tc.cv2.remap(raw + 200, -x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            tc.cv2.blendLinear(face, raw[region], np.ones_like(x), np.zeros_like(x), dst=output[region])
            probe.finish(((output, None, True), {}))
        hand = SimpleNamespace(area=np.s_[4:6, 7:9], opacity=np.ones((2, 2), np.float32))
        assert live.preserve_hand(raw, output, hand) == 4
        probe.publish(7, output, 3.0)
        assert probe.samples[0].occluded.sum() == 4
        assert probe.samples[0].warp_audit()["folded_pixels"] == 68
    finally:
        probe.close()
    assert live.preserve_hand is preserve
