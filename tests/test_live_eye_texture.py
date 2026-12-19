"""A closed camera reference must not stretch one texture row over an open eye."""

import cv2
import numpy as np
import pytest

from imageguard.evaluation.face_mesh import EYE_CONTOURS
from imageguard.evaluation.live_eye_texture import _collapsed, recover_eye_texture
from imageguard.evaluation.tracker_compositor import FaceTrackerCompositor


def _scene():
    frame = np.full((164, 240, 3), 170, np.uint8)
    mesh = np.zeros((478, 2), np.float32)
    theta = np.arange(16) * np.pi / 8
    for center, ids in zip((80, 160), EYE_CONTOURS, strict=True):
        cv2.rectangle(frame, (center - 34, 45), (center + 34, 107), (32, 32, 32), 4)
        mesh[list(ids)] = np.column_stack((center - 14 * np.cos(theta), 74 + 5 * np.sin(theta)))
    cv2.line(frame, (114, 68), (126, 68), (24, 24, 24), 5)
    pts = np.float32([[80, 74], [160, 74], [120, 92], [95, 120], [145, 120]])
    return frame, mesh, pts


def _render(monkeypatch, enabled, *, closed=True, occluded=False, collapse=True):
    monkeypatch.setenv("IMAGEGUARD_LIVE_EYE_TEXTURE", str(int(enabled)))
    frame, mesh, pts = _scene()
    prior = mesh.copy()
    if closed:
        prior[list(EYE_CONTOURS[0]), 1] = 74
    texture = np.full_like(frame, 120)
    texture[71:74, 72:89] = 25
    texture[75:78, 72:89] = 210
    offsets = np.zeros((*frame.shape[:2], 2), np.float32)
    if collapse:
        offsets[60:89, 55:106, 1] = (74 - np.arange(60, 89))[:, None]
    mask = np.ones(frame.shape[:2], np.float32)
    if occluded:
        mask[50:98, 54:107] = 0
    comp = FaceTrackerCompositor(fade_seconds=0)
    comp.update(
        texture, pts, face_crop=texture, crop_mat=np.eye(2, 3), crop_mask=mask,
        generated_mesh=mesh, mesh_landmarks=prior, crop_fit_offsets=offsets,
    )
    # Only the crop fit collapses in this fixture. Isolate it from motion estimation.
    monkeypatch.setattr(comp, "_live_motion_maps", lambda *a, **kw: None)
    out, state = comp.composite(frame, pts, mesh_landmarks=mesh, mesh_current=True)
    assert state == "pasted" and comp.last_decision["model_eyes"] == 2
    return out


def test_reopened_eye_uses_distinct_donor_rows(monkeypatch):
    old = _render(monkeypatch, False)
    new = _render(monkeypatch, True)
    assert np.array_equal(old[72, 80], old[76, 80])
    assert new[72, 80, 0] < 50 and new[76, 80, 0] > 185
    changed = np.any(old != new, axis=2)
    changed[64:85, 60:101] = False
    assert not changed.any()


@pytest.mark.parametrize("opts", [{"closed": False}, {"occluded": True}, {"collapse": False}])
def test_unchanged_when_not_needed(monkeypatch, opts):
    np.testing.assert_array_equal(_render(monkeypatch, False, **opts), _render(monkeypatch, True, **opts))


def test_subpixel_lid_includes_last_rounded_row():
    theta = np.arange(16) * np.pi / 8
    eye = np.float32(np.column_stack((20.75 - 12 * np.cos(theta), 16.75 + 4 * np.sin(theta))))
    uv = np.stack(np.indices((32, 48), dtype=np.float32)[::-1], axis=-1)
    uv[..., 1] = 0
    assert _collapsed(uv, eye, 24.0)
    # The bottom vertex at 20.75 rounds into row 21. Excluding that row
    # would see only 18 units of source area instead of 28.
    uv[21:, :, 1] = 2
    assert not _collapsed(uv, eye, 24.0)


def test_thin_but_ordered_texture_preserves_live_blink():
    _, mesh, _ = _scene()
    eye = mesh[list(EYE_CONTOURS[0])]
    uv = np.stack(np.indices((164, 240), dtype=np.float32)[::-1], axis=-1)
    uv[..., 1] *= 0.05
    assert not _collapsed(uv, eye, 28.0)
    uv[..., 1] *= -1
    assert _collapsed(uv, eye, 28.0)


@pytest.mark.parametrize("case", ["edge", "inverted", "outside", "blink", "blocked", "nan_map"])
def test_invalid_eye_does_not_paint(case):
    frame, mesh, _ = _scene()
    before = frame.copy()
    eye = mesh[list(EYE_CONTOURS[0])]
    donor = eye.copy()
    uv = np.zeros((*frame.shape[:2], 2), np.float32)
    protected = np.zeros(frame.shape[:2], np.float32)
    if case == "edge":
        eye[:, 0] -= 70
    elif case == "inverted":
        donor[:, 1] = 148 - donor[:, 1]
    elif case == "outside":
        donor[:, 0] += 200
    elif case == "blink":
        eye[:, 1] = 74
    elif case == "blocked":
        protected.fill(1)
    else:
        uv[74, 80] = np.nan
    assert not recover_eye_texture(
        frame, np.zeros_like(frame), uv, eye, donor, np.zeros_like(protected), protected, 3,
    )
    np.testing.assert_array_equal(frame, before)
