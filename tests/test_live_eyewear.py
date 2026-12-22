"""A second frame inside real lenses must never cover the current eyelids."""

import cv2
import numpy as np
import pytest

from imageguard.evaluation.live_eyewear import protect_dark_rims
from imageguard.evaluation.tracker_compositor import FaceTrackerCompositor


def _glasses(tilt, blink, bridge=True):
    frame = np.full((164, 240, 3), 170, np.uint8)
    for x in (80, 160):
        cv2.rectangle(frame, (x - 34, 45), (x + 34, 107), (32, 32, 32), 4)
        cv2.ellipse(frame, (x, 74), (13, 1 if blink else 5), 0, 0, 360, (40, 40, 40), -1)
    if bridge:
        cv2.line(frame, (114, 68), (126, 68), (24, 24, 24), 5)
    rot = cv2.getRotationMatrix2D((120, 74), tilt, 1)
    frame = cv2.warpAffine(frame, rot, (240, 164), borderMode=cv2.BORDER_REPLICATE)
    mesh = np.zeros((478, 2), np.float32)
    mesh[[33, 133, 362, 263]] = [[66, 74], [94, 74], [146, 74], [174, 74]]
    return frame, cv2.transform(mesh[None], rot)[0] + [9, 17], rot


def _light_glasses(yaw=0, pitch=0, roll=0, *, bridge=True):
    """Project a wire frame 14 mm ahead of a synthetic 63 mm eye baseline."""
    from imageguard.evaluation.face_mesh import BROW_CONTOURS, EYE_CONTOURS

    rotation = cv2.Rodrigues(np.deg2rad([float(pitch), yaw, roll]))[0]
    origin = np.array([120, 74])

    def project(x, y, depth=0):
        return origin + (rotation[:2] @ (x, -y, depth * 80 / 63)) * (1, -1)

    frame = np.full((164, 240, 3), 135, np.uint8)
    mesh = np.zeros((478, 2), np.float32)
    for cx, eye, brow in zip((-40, 40), EYE_CONTOURS, BROW_CONTOURS, strict=True):
        for indices, dy, radius in ((eye, 0, 5), (brow, -26, 3)):
            t = np.arange(len(indices)) * 2 * np.pi / len(indices)
            pts = [project(cx - 15 * np.cos(a), dy + radius * np.sin(a)) for a in t]
            mesh[list(indices)] = pts
            cv2.fillPoly(frame, [np.rint(pts).astype(np.int32)], (225, 225, 225))
        arc = [project(cx + 33 * np.cos(a), 5 + 27 * np.sin(a), 14)
               for a in np.linspace(0, 2 * np.pi, 160)]
        cv2.polylines(frame, [np.rint(arc).astype(np.int32)], True, (238, 238, 238), 1, cv2.LINE_AA)
    if bridge:
        a, b = [np.rint(project(x, -6, 14)).astype(int) for x in (-11, 11)]
        cv2.line(frame, a, b, (238, 238, 238), 1, cv2.LINE_AA)
    return frame, mesh, tuple(rotation[2]), project


@pytest.mark.parametrize("yaw,pitch,roll", [(0, 0, 0), (27, 13, -15), (-28, -9, 17)])
def test_light_rim_follows_raised_plane_and_excludes_eyes_and_brows(yaw, pitch, roll):
    from imageguard.evaluation import live_eyewear as le
    from imageguard.evaluation.face_mesh import BROW_CONTOURS, EYE_CONTOURS

    frame, mesh, view, project = _light_glasses(yaw, pitch, roll)
    mesh += (9, 17)
    matrix = le._rim_plane(mesh, 9, 17, view)
    for x, y in [(0, -6), (40, 32), (-73, 5)]:
        np.testing.assert_allclose(matrix @ [92 + x, 36 + y, 1], project(x, y, 14), atol=1e-4)
    original = frame.copy()
    alpha = np.ones(frame.shape[:2], np.float32)
    assert le._apply_layers(alpha, le.current_light_rims(frame, mesh, 9, 17, view))
    np.testing.assert_array_equal(frame, original)
    for x, y in [(0, -6), (40, 32), (-40, 32), (-73, 5), (73, 5)]:
        u, v = np.rint(project(x, y, 14)).astype(int)
        assert alpha[v, u] < 0.25
    for indices in (*EYE_CONTOURS, *BROW_CONTOURS):
        area = np.zeros_like(alpha)
        cv2.fillPoly(area, [np.rint(mesh[list(indices)] - (9, 17)).astype(np.int32)], 1)
        if indices in BROW_CONTOURS:
            area = cv2.dilate(area, np.ones((5, 5), np.uint8))
        assert np.all(alpha[area > 0] == 1)
    assert alpha[144, 120] == 1 and alpha[12, 10] == 1


def test_light_rim_rejects_incomplete_evidence_and_invalid_pose():
    from imageguard.evaluation import live_eyewear as le

    frame, mesh, view, _ = _light_glasses()
    for invalid in (None, (np.nan, 0, 1), (0, 0, 1.8), (0.96, 0, 0.28), (0, 0, -1)):
        assert not le.current_light_rims(frame, mesh, 0, 0, invalid)
    broken = mesh.copy()
    broken[33, 0] = np.nan
    assert not le.current_light_rims(frame, broken, 0, 0, view)
    assert not le.current_light_rims(frame, mesh[:5], 0, 0, view)
    assert not le.current_light_rims(_light_glasses(bridge=False)[0], mesh, 0, 0, view)
    frame[:, 140:] = 135
    assert not le.current_light_rims(frame, mesh, 0, 0, view)
    noise = np.random.default_rng(219).normal(135, 14, frame.shape)
    assert not le.current_light_rims(noise.astype(np.uint8), mesh, 0, 0, view)


def test_light_rim_leaves_moving_cheek_highlights_outside_the_frame():
    from imageguard.evaluation import live_eyewear as le

    frame, mesh, view, _ = _light_glasses()
    for cx, width in ((72, 3), (72, 8), (80, 15), (169, 11)):
        live = frame.copy()
        start = cx - width // 2
        live[113:116, start:start + width] = 255
        alpha = np.ones(frame.shape[:2], np.float32)
        assert le._apply_layers(alpha, le.current_light_rims(live, mesh, 0, 0, view))
        assert alpha[106, 80] < 0.25 and alpha[106, 160] < 0.25
        assert np.all(alpha[111:118, start - 2:start + width + 2] == 1)


def test_light_rim_rejects_grain_but_allows_a_dim_hinge():
    from imageguard.evaluation import live_eyewear as le

    frame, mesh, view, _ = _light_glasses()
    rng = np.random.default_rng(56)
    for level in (15, 20, 30):
        for _ in range(16):
            grain = np.clip(rng.normal(135, level, frame.shape), 0, 255).astype(np.uint8)
            assert not le.current_light_rims(grain, mesh, 0, 0, view)
    # Both arcs of the far lens remain visible while its hinge turns away.
    frame[54:87, 182:] = 135
    assert le.current_light_rims(frame, mesh, 0, 0, view)
    frame[54:87, :58] = 135
    assert not le.current_light_rims(frame, mesh, 0, 0, view)


@pytest.mark.parametrize("v2,swap_eyes", [(True, True), (True, False), (False, True)])
def test_light_rim_requires_current_view_and_explicit_v2_eye_swap(monkeypatch, v2, swap_eyes):
    from imageguard.evaluation import tracker_compositor
    from imageguard.evaluation.live_eyewear import EyewearConfig

    monkeypatch.setattr(tracker_compositor, "_remove_extra_fringe",
                        lambda *args: pytest.fail("wire reflection triggered hair restoration"))
    frame, mesh, view, _ = _light_glasses()
    pts = np.float32([[80, 74], [160, 74], [120, 92], [95, 120], [145, 120]])
    crop = np.full_like(frame, 98)
    comp = FaceTrackerCompositor(
        fade_seconds=0, full_face=True, coherent_3d_mode=v2,
        eyewear=EyewearConfig(rim_only=swap_eyes),
    )
    comp.update(crop, pts, face_crop=crop, crop_mat=np.eye(2, 3),
                crop_mask=np.ones(frame.shape[:2], np.float32), mesh_view=view)
    expected = v2 and swap_eyes
    for image, current, ray, active in (
        (frame, True, view, expected), (frame, False, view, False),
        (frame, True, None, False), (np.full_like(frame, 135), True, view, False),
    ):
        out, state = comp.composite(image, pts, mesh_landmarks=mesh, mesh_current=current, mesh_view=ray)
        assert state == "pasted"
        assert bool(comp.last_decision.get("light_rim")) == active
        assert comp._lens_confirmed_at is None
        if active:
            assert comp.last_decision["rim_only"]
            assert out[68, 120, 0] > 185
            assert out[74, 80, 0] < 130


@pytest.mark.parametrize("tilt,blink", [(0, False), (17, True), (-19, False)])
def test_lenses_preserve_webcam_eyes_and_exclude_inner_generated_rim(tilt, blink):
    frame, mesh, rot = _glasses(tilt, blink)
    original = frame.copy()
    alpha = np.ones(frame.shape[:2], np.float32)
    assert protect_dark_rims(frame, alpha, mesh, 9, 17, keep_lenses=True)
    for x in (80, 160):
        # A wrong projected rim sits inside the real lens during a turn.
        for y in (74, 89, 98, 107):
            for dx in (-16, 0, 16):
                col, row = np.rint(rot @ [x + dx, y, 1]).astype(int)
                assert alpha[row, col] < 0.01
    assert alpha[144, 120] == alpha[20, 10] == 1
    np.testing.assert_array_equal(frame, original)


def test_disconnected_dark_edges_cannot_reveal_camera_eyes():
    frame, mesh, _ = _glasses(0, False, bridge=False)
    alpha = np.ones(frame.shape[:2], np.float32)
    assert not protect_dark_rims(frame, alpha, mesh, 9, 17, keep_lenses=True)
    assert np.all(alpha == 1)


@pytest.mark.parametrize("direction", [-1, 1])
def test_profile_preserves_near_temple_without_exposing_far_side(direction, monkeypatch):
    frame, mesh, _ = _glasses(0, False)
    # The central bridge is still visible, but the hinge is outside the lens crop.
    hinge = 120 - direction * 94
    cv2.line(frame, (120 - direction * 74, 55), (hinge, 51), (24, 24, 24), 4)
    mesh[168] = (120 + direction * 16 + 9, 68 + 17)
    mesh[6] = mesh[168] + (0, 14)
    alpha = np.ones(frame.shape[:2], np.float32)
    assert protect_dark_rims(frame, alpha, mesh, 9, 17, keep_lenses=True)
    assert alpha[51, hinge] < 0.02
    assert alpha[51, 240 - hinge] == alpha[144, 120] == 1
    assert alpha[74, 80] == alpha[74, 160] == 0

    original = np.ones_like(alpha)
    assert protect_dark_rims(frame, original, mesh, 9, 17, keep_lenses=True, keep_temples=False)
    assert original[51, hinge] == 1
    assert np.all(alpha <= original + 1e-6)
    mesh[168] = np.nan
    invalid = np.ones_like(alpha)
    assert protect_dark_rims(frame, invalid, mesh, 9, 17, keep_lenses=True)
    np.testing.assert_array_equal(invalid, original)
    monkeypatch.setenv("IMAGEGUARD_LIVE_KEEP_TEMPLES", "0")
    assert not FaceTrackerCompositor().eyewear.keep_temples


def test_temple_fades_in_at_the_edge_of_a_cropped_frame():
    frame, mesh, _ = _glasses(0, False)
    # The camera ROI starts inside the arm, 24 pixels into the image.
    weights = []
    for shift in (0, 10, 11, 12, 13, 25):
        mesh[168] = (120 + shift + 9, 68 + 17)
        mesh[6] = mesh[168] + (0, 14)
        alpha = np.ones(frame[:, 24:].shape[:2], np.float32)
        assert protect_dark_rims(frame[:, 24:], alpha, mesh, 33, 17, keep_lenses=True)
        weights.append(alpha[51, 2])
        assert alpha[144, 2] == 1
    assert weights[0] == weights[1] == weights[-1] == 1
    assert weights[1] > weights[2] > weights[3] > weights[4]
    assert weights[4] < 0.02


def _crossing_glasses(tilt, height, bend, *, missing=False, wide_lash=False):
    """Dark upper rim crosses the lid when the wearer looks over low lenses."""
    from imageguard.evaluation.live_eyewear import _apply_layers, current_rims

    frame = np.full((164, 240, 3), 165, np.uint8)
    mesh = np.zeros((478, 2), np.float32)
    mesh[[33, 133, 362, 263]] = [[66, 74], [94, 74], [146, 74], [174, 74]]
    for cx in (80, 160):
        if wide_lash and cx == 80:
            cv2.rectangle(frame, (63, 72), (97, 76), (32, 32, 32), -1)
        else:
            cv2.ellipse(frame, (cx, 74), (12, 3), 0, 0, 360, (32, 32, 32), -1)
        cv2.polylines(frame, [np.int32([
            [cx - 34, height], [cx - 34, 113], [cx + 34, 113], [cx + 34, height],
        ])], False, (36, 36, 36), 3)
        x = np.arange(-34, 35)
        y = height - bend * (1 - (x / 34) ** 2)
        pts = np.rint(np.column_stack((cx + x, y))).astype(np.int32)
        # Even a dark lash between two stubs is not a continuous bar.
        arcs = [pts[:13], pts[-13:]] if missing and cx == 80 else [pts]
        cv2.polylines(frame, arcs, False, (30, 30, 30), 3)
    cv2.line(frame, (114, 78), (126, 78), (24, 24, 24), 4)
    rot = cv2.getRotationMatrix2D((120, 74), tilt, 1)
    frame = cv2.warpAffine(frame, rot, (240, 164), borderMode=cv2.BORDER_REPLICATE)
    mesh = cv2.transform(mesh[None], rot)[0]
    layers = current_rims(
        frame, mesh, 0, 0, keep_lenses=True, follow_bridge=False, compact_lenses=True,
        keep_temples=False, pending=None, rim_only=True,
    )
    assert layers and not layers[0].obstructed
    alpha = np.ones(frame.shape[:2], np.float32)
    _apply_layers(alpha, layers)

    def opacity(x, y):
        col, row = np.rint(rot @ [x, y, 1]).astype(int)
        return alpha[row, col]

    return opacity


@pytest.mark.parametrize("tilt", [0, 18, -21])
@pytest.mark.parametrize("height,bend", [(69, 0), (74, 0), (77, 3)])
def test_crossing_upper_rim_preserves_only_the_observed_bar(tilt, height, bend):
    opacity = _crossing_glasses(tilt, height, bend)
    for cx in (80, 160):
        for dx in (-13, 0, 13):
            y = height - bend * (1 - (dx / 34) ** 2)
            assert opacity(cx + dx, y) < 0.15
        assert opacity(cx, 81) > 0.95
        if height == 69:
            assert opacity(cx, 74) > 0.95  # still the generated iris


@pytest.mark.parametrize("tilt,wide_lash", [(0, False), (-15, False), (0, True)])
def test_crossing_gap_does_not_preserve_an_isolated_lash_or_disable_other_eye(tilt, wide_lash):
    opacity = _crossing_glasses(tilt, 74, 0, missing=True, wide_lash=wide_lash)
    assert opacity(80, 74) > 0.95
    assert opacity(160, 74) < 0.15


def test_low_sitting_glasses_follow_the_bridge_below_the_eye_line():
    frame, mesh, _ = _glasses(0, False)
    # The same glasses have slipped down the nose. Their lower edge is now
    # below the old fixed search band while the eye landmarks haven't moved.
    frame = cv2.warpAffine(frame, np.float32([[1, 0, 0], [0, 1, 12]]), (240, 164))
    alpha = np.ones(frame.shape[:2], np.float32)
    assert protect_dark_rims(frame, alpha, mesh, 9, 17, keep_lenses=True)
    assert alpha[74, 80] == alpha[119, 160] == 0
    assert alpha[147, 120] == 1


@pytest.mark.parametrize("covered", [80, 160])
def test_opaque_object_over_one_lens_keeps_visible_eye(covered):
    frame, mesh, _ = _glasses(0, True)
    visible = 240 - covered
    cv2.rectangle(frame, (covered - 36, 70), (covered + 36, 160), (126, 99, 78), -1)
    alpha = np.ones(frame.shape[:2], np.float32)
    assert protect_dark_rims(frame, alpha, mesh, 9, 17, keep_lenses=True)
    assert alpha[74, visible] == alpha[98, visible] == alpha[94, covered] == 0
    assert alpha[145, 120] == 1
    # With no visible outer edge an eyebrow plus nose shadow is insufficient.
    frame[:, visible + (30 if visible > 120 else -42) : visible + (42 if visible > 120 else -30)] = 170
    alpha.fill(1)
    assert not protect_dark_rims(frame, alpha, mesh, 9, 17, keep_lenses=True)
    assert np.all(alpha == 1)


@pytest.mark.parametrize("direction", [-1, 1])
def test_turn_protects_offset_rim_without_covering_eye(direction):
    from imageguard.evaluation.live_eyewear import _apply_layers, current_rims

    frame, mesh, _ = _glasses(0, False)
    mesh[168] = (120 + 9 + direction * 14, 74 + 17)
    mesh[6] = mesh[168] + [0, 14]
    layers = current_rims(
        frame, mesh, 9, 17, keep_lenses=True, follow_bridge=True, compact_lenses=True,
        keep_temples=True, pending=None, rim_only=True,
    )
    alpha = np.ones(frame.shape[:2], np.float32)
    assert _apply_layers(alpha, layers)
    # A second generated wall 11 samples inside the real one must be hidden.
    assert alpha[74, 120 + direction * 63] < 0.20
    assert alpha[74, 120 + direction * 40] > 0.90


@pytest.mark.parametrize("offset", [-14, 14, 8, 0])
@pytest.mark.parametrize("fast", [False, True])
def test_live_glasses_anchor_both_eyes_only_on_turn(offset, fast):
    from imageguard.evaluation.face_mesh import EYE_CONTOURS
    from imageguard.evaluation.live_eyewear import EyewearConfig

    frame, mesh, _ = _glasses(0, False)
    mesh -= [9, 17]
    theta = np.arange(16) * np.pi / 8
    for center, indices in zip((80, 160), EYE_CONTOURS, strict=True):
        mesh[list(indices)] = np.column_stack((center - 14 * np.cos(theta), 74 + 5 * np.sin(theta)))
    mesh[168] = (120 + offset, 74)
    mesh[6] = (120 + offset, 88)
    pts = np.float32([[80, 74], [160, 74], [120, 92], [95, 120], [145, 120]])
    comp = FaceTrackerCompositor(
        fade_seconds=0, full_face=True, coherent_3d_mode=True, model_eyes=True, fast_preview=fast,
        eyewear=EyewearConfig(rim_only=True),
    )
    crop = np.full_like(frame, 120)
    comp.update(crop, pts, face_crop=crop, crop_mat=np.eye(2, 3),
                crop_mask=np.ones(frame.shape[:2], np.float32), generated_mesh=mesh)
    shown, state = comp.composite(frame, pts, mesh_landmarks=mesh, mesh_current=True)
    assert state == "pasted" and comp.last_decision["camera_lenses"]
    assert comp.eyewear.rim_only
    if fast:
        assert comp._blend_workspace is not None
        workspace = comp._blend_workspace
        subsequent, _ = comp.composite(frame, pts, mesh_landmarks=mesh, mesh_current=True)
        assert comp._blend_workspace is workspace
        np.testing.assert_array_equal(shown, subsequent)
        comp.reset()
        assert comp._blend_workspace is None
    for x in (80, 160):
        np.testing.assert_array_equal(shown[74, x], (frame if offset else crop)[74, x])
        np.testing.assert_array_equal(shown[107, x], frame[107, x])
    assert not np.array_equal(shown[120, 120], frame[120, 120])


def test_strong_profile_can_reacquire_without_renewing_old_rims(monkeypatch):
    from imageguard.evaluation import tracker_compositor as tc
    from imageguard.evaluation.live_eyewear import EyewearConfig

    frame, mesh, _ = _glasses(0, False)
    mesh -= [9, 17]
    mesh[[168, 6]] = [[100, 68], [98, 84]]
    pts = np.float32([[80, 74], [160, 74], [120, 92], [95, 120], [145, 120]])
    comp = FaceTrackerCompositor(
        fade_seconds=0, coherent_3d_mode=True, eyewear=EyewearConfig(rim_only=True),
    )
    crop = np.full_like(frame, 120)
    comp.update(crop, pts, face_crop=crop, crop_mat=np.eye(2, 3),
                crop_mask=np.ones(frame.shape[:2], np.float32))
    monkeypatch.setattr(tc, "current_rims", lambda *a, **kw: ())
    # No arm visible. Even a pair of rectangles is insufficient.
    comp.composite(frame, pts, mesh_landmarks=mesh, mesh_current=True)
    assert not comp.last_decision.get("camera_lenses")
    cv2.line(frame, (160, 60), (229, 55), (30, 30, 30), 4)
    shown, _ = comp.composite(frame, pts, mesh_landmarks=mesh, mesh_current=True)
    assert comp.last_decision.get("profile_rims")
    assert comp._lens_confirmed_at is None
    np.testing.assert_array_equal(shown[74, 160], frame[74, 160])
    comp.composite(frame, pts, mesh_landmarks=mesh, mesh_current=False)
    assert not comp.last_decision.get("camera_lenses")


def test_rim_only_recovers_current_profile_without_extending_confirmation(monkeypatch):
    from imageguard.evaluation import tracker_compositor as tc
    from imageguard.evaluation.live_eyewear import EyewearConfig

    frame, mesh, _ = _glasses(0, False)
    mesh -= [9, 17]
    pts = np.float32([[80, 74], [160, 74], [120, 92], [95, 120], [145, 120]])
    comp = FaceTrackerCompositor(fade_seconds=0, eyewear=EyewearConfig(rim_only=True))
    crop = np.full_like(frame, 120)
    comp.update(crop, pts, face_crop=crop, crop_mat=np.eye(2, 3),
                crop_mask=np.ones(frame.shape[:2], np.float32))
    comp.composite(frame, pts, mesh_landmarks=mesh, mesh_current=True)
    confirmed = comp._lens_confirmed_at
    assert confirmed is not None
    monkeypatch.setattr(tc, "current_rims", lambda *a, **kw: ())
    monkeypatch.setattr(tc, "recover_blurred_rims", lambda *a: False)
    monkeypatch.setattr(tc, "recover_profile_rims", lambda *a, require_outer_wall: not require_outer_wall)
    comp.composite(frame, pts, mesh_landmarks=mesh, mesh_current=True)
    assert comp.last_decision.get("profile_rims")
    assert comp._lens_confirmed_at == confirmed
    comp._lens_confirmed_at -= 2
    comp.composite(frame, pts, mesh_landmarks=mesh, mesh_current=True)
    assert not comp.last_decision.get("profile_rims")


def test_keep_camera_lenses_switch(monkeypatch):
    monkeypatch.delenv("IMAGEGUARD_LIVE_KEEP_LENSES", raising=False)
    assert FaceTrackerCompositor().eyewear.keep_lenses
    monkeypatch.setenv("IMAGEGUARD_LIVE_KEEP_LENSES", "0")
    assert not FaceTrackerCompositor().eyewear.keep_lenses


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("shift", [9, 10, 12, 18])
def test_side_glasses_follow_projected_bridge_in_shadow(direction, shift):
    frame, mesh, _ = _glasses(0, False)
    frame[:] = 156
    bridge = 120 + direction * shift
    for left, right in ((44, bridge - 6), (bridge + 6, 196)):
        cv2.rectangle(frame, (left, 62), (right, 112), (42, 42, 42), 4)
    cv2.line(frame, (bridge - 6, 74), (bridge + 6, 74), (35, 35, 35), 4)
    side = slice(bridge + 3, None) if direction > 0 else slice(None, bridge - 3)
    frame[:, side] //= 4
    mesh[168] = (bridge + 9, 74 + 17)
    mesh[6] = (bridge + 9, 88 + 17)
    alpha = np.ones(frame.shape[:2], np.float32)
    original = frame.copy()
    assert not protect_dark_rims(frame, alpha, mesh, 9, 17, keep_lenses=True, follow_bridge=False)
    assert np.all(alpha == 1)
    assert protect_dark_rims(frame, alpha, mesh, 9, 17, keep_lenses=True)
    np.testing.assert_array_equal(original, frame)
    for x in (80, 160):
        assert alpha[74, x] == alpha[99, x] == 0
    assert alpha[74, bridge] < 0.1
    assert np.max(alpha[85:104, bridge - 3 : bridge + 4]) < 0.01
    assert alpha[143, 120] == 1
    if shift in (9, 10, 12):
        from imageguard.evaluation.live_eyewear import (
            EyewearConfig,
            LensWorker,
            current_rims,
        )

        worker = LensWorker()
        try:
            for enabled in (False, True):
                config = EyewearConfig(turn_bridge=enabled)
                expected = enabled or shift >= 12
                job = worker.track(frame, mesh, 9, 17, config)
                assert job is not None
                assert bool(job.result(timeout=2)) == expected
                for pending in (None, job):
                    layers = current_rims(
                        frame, mesh, 9, 17, keep_lenses=True, follow_bridge=True,
                        compact_lenses=True, keep_temples=True, pending=pending, turn_bridge=enabled,
                    )
                    assert bool(layers) == expected
        finally:
            worker.close()
    # Invalid geometry or an absent far lens must never expose raw eyes.
    alpha.fill(1)
    broken = mesh.copy()
    broken[168] = np.nan
    assert not protect_dark_rims(frame, alpha, broken, 9, 17, keep_lenses=True)
    frame[:, side] = 39
    assert not protect_dark_rims(frame, alpha, mesh, 9, 17, keep_lenses=True)
    assert np.all(alpha == 1)


@pytest.mark.parametrize("current", [True, False])
def test_first_clean_texture_can_use_only_current_camera_lenses(current):
    frame, mesh, _ = _glasses(0, True)
    points = np.float32([[80, 74], [160, 74], [120, 92], [95, 120], [145, 120]])
    comp = FaceTrackerCompositor(fade_seconds=0)
    crop = np.full_like(frame, 120)
    comp.update(
        crop, points, face_crop=crop, crop_mat=np.eye(2, 3),
        crop_mask=np.ones(frame.shape[:2], np.float32),
    )
    shown, state = comp.composite(
        frame, points, mesh_landmarks=mesh - [9, 17], mesh_current=current,
    )
    assert state == "pasted"
    assert bool(comp.last_decision.get("camera_lenses")) == current
    if current:
        np.testing.assert_array_equal(shown[74, 80], frame[74, 80])
        np.testing.assert_array_equal(shown[92, 160], frame[92, 160])
    else:
        np.testing.assert_array_equal(shown[74, 80], crop[74, 80])


@pytest.mark.parametrize("turn", [False, True])
@pytest.mark.parametrize("mode,blink,generated,covered", [
    ("1", False, True, None), ("1", True, True, None),
    ("0", False, True, None), ("1", False, False, None),
    ("1", False, True, 80), ("1", False, True, 160),
])
def test_model_eyes_inside_real_glasses(monkeypatch, mode, blink, generated, covered, turn):
    from imageguard.evaluation.face_mesh import BROW_CONTOURS, EYE_CONTOURS

    monkeypatch.setenv("IMAGEGUARD_LIVE_MODEL_EYES", mode)
    frame, mesh, _ = _glasses(0, blink)
    mesh -= [9, 17]
    theta = np.arange(16) * np.pi / 8
    brow_angle = np.arange(10) * np.pi / 5
    mesh[list(BROW_CONTOURS[0])] = np.column_stack(
        (80 - 17 * np.cos(brow_angle), 37 + 4 * np.sin(brow_angle))
    )
    for center, indices in zip((80, 160), EYE_CONTOURS, strict=True):
        mesh[list(indices)] = np.column_stack(
            (center - 14 * np.cos(theta), 74 + (0.3 if blink else 5) * np.sin(theta))
        )
    points = np.float32([[80, 74], [160, 74], [120, 92], [95, 120], [145, 120]])
    comp = FaceTrackerCompositor(fade_seconds=0)
    crop = np.full_like(frame, 120)
    mask = np.ones(frame.shape[:2], np.float32)
    if turn:
        # A moderate turn may retry bilateral detection, but a confirmed
        # obstruction must still prevent the model from painting either eye.
        mesh[168] = (130, 74)
        mesh[6] = (130, 88)
    if covered:
        cv2.rectangle(frame, (covered - 36, 70), (covered + 36, 160), (126, 99, 78), -1)
    else:
        mask[62:86, 146:174] = 0  # Already occluded, must never be painted back.
    comp.update(
        crop, points, face_crop=crop, crop_mat=np.eye(2, 3), crop_mask=mask,
        generated_mesh=mesh if generated else None,
    )
    shown, state = comp.composite(frame, points, mesh_landmarks=mesh, mesh_current=True)
    assert state == "pasted" and comp.last_decision["camera_lenses"]
    use_model = generated and not blink and mode == "1" and not covered
    np.testing.assert_array_equal(shown[74, 80], (crop if use_model else frame)[74, 80])
    if not covered:
        use_brow = generated and mode == "1"
        np.testing.assert_array_equal(shown[37, 80], (crop if use_brow else frame)[37, 80])
    for y, x in [(74, 160), (68, 120), (107, 80), (45, 160), (94, 80)]:
        np.testing.assert_array_equal(shown[y, x], frame[y, x])


@pytest.mark.parametrize("tilt", [0, 15, -15])
def test_hairline_above_brows_does_not_replace_model_brows_or_eyes(monkeypatch, tilt):
    from imageguard.evaluation.face_mesh import BROW_CONTOURS, EYE_CONTOURS

    frame, mesh, rot = _glasses(tilt, False)
    mesh -= [9, 17]
    theta = np.arange(16) * np.pi / 8
    for x, ids, eyes in zip((80, 160), BROW_CONTOURS, EYE_CONTOURS, strict=True):
        outline = np.float32([[x + dx, y] for dx, y in
                              [(22, 35), (12, 33), (0, 32), (-12, 33), (-22, 35)]])
        mesh[list(ids[5:])] = cv2.transform(outline[None], rot)[0]
        lids = np.column_stack((x - 14 * np.cos(theta), 74 + 5 * np.sin(theta)))
        mesh[list(eyes)] = cv2.transform(lids[None], rot)[0]
    pts = cv2.transform(np.float32([[[80, 74], [160, 74], [120, 92], [95, 120], [145, 120]]]), rot)[0]
    crop = np.full_like(frame, 120)
    cv2.line(crop, (118, 0), (121, 26), (28, 28, 28), 5)
    crop = cv2.warpAffine(crop, rot, (240, 164), borderMode=cv2.BORDER_REPLICATE)
    results = []
    for mode in ("0", "1"):
        monkeypatch.setenv("IMAGEGUARD_LIVE_KEEP_HAIRLINE", mode)
        comp = FaceTrackerCompositor(fade_seconds=0)
        comp.update(frame, pts, face_crop=crop, crop_mat=np.eye(2, 3),
                    crop_mask=np.ones(frame.shape[:2], np.float32), generated_mesh=mesh)
        result, state = comp.composite(frame, pts, mesh_landmarks=mesh, mesh_current=True)
        assert state == "pasted"
        assert comp.last_decision["model_eyes"] == 2
        results.append(result)
    for y in (16, 39, 74, 120):
        col, row = np.rint(rot @ [120, y, 1]).astype(int)
        expected = frame if y == 16 else results[0]
        np.testing.assert_array_equal(results[1][row, col], expected[row, col])
    # A uniform difference in skin tone is not hair.
    col, row = np.rint(rot @ [90, 16, 1]).astype(int)
    np.testing.assert_array_equal(results[1][row, col], results[0][row, col])
    for x in (80, 160):
        for y in (35, 74):
            col, row = np.rint(rot @ [x, y, 1]).astype(int)
            np.testing.assert_array_equal(results[1][row, col], crop[row, col])
            np.testing.assert_array_equal(results[1][row, col], results[0][row, col])


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("fault", ["tip", "vertical", "interior", "large", "above", "low", "both"])
def test_hairline_fold_at_far_brow(side, fault):
    from imageguard.evaluation.face_mesh import BROW_CONTOURS
    from imageguard.evaluation.tracker_compositor import _remove_extra_fringe

    arch = np.float32([
        [25, 46], [35, 38], [45, 36], [58, 37], [70, 38],
        [110, 38], [122, 37], [135, 36], [145, 38], [155, 46],
    ])
    arch[0, 0] = 36
    if fault == "vertical":
        arch[0, 0] = 35
    elif fault == "interior":
        arch[0, 0], arch[2, 0] = 25, 34
    elif fault == "large":
        arch[0, 0] = 43
    elif fault == "above":
        arch[0, 1] = 30
    elif fault == "low":
        arch[0, 1] = 62
    elif fault == "both":
        arch[-1, 0] = 144
    if side == "right":
        arch = arch[::-1].copy()
        arch[:, 0] = 180 - arch[:, 0]
    mesh = np.zeros((478, 2), np.float32)
    mesh[list(BROW_CONTOURS[0][:4:-1] + BROW_CONTOURS[1][:4:-1])] = arch + [8, 12]
    camera = np.full((90, 180, 3), 150, np.uint8)
    model = camera.copy()
    model[:, 88:93] = 30
    alpha = np.ones(camera.shape[:2], np.float32)
    _remove_extra_fringe(alpha, camera, model, mesh, 8, 12, 70.0)
    if fault in ("tip", "vertical"):
        assert alpha[22, 90] < 0.05
        assert np.all(alpha[37:] == 1)
        assert np.all(alpha[:, :88] == 1)
    else:
        assert np.all(alpha == 1)


@pytest.mark.parametrize("mode", ["1", "0", "parallel"])
def test_recheck_missing_mesh_frames_use_current_lenses_within_gap(monkeypatch, mode):
    from concurrent.futures import Future
    from types import SimpleNamespace

    from imageguard.evaluation import live_eyewear
    from imageguard.evaluation import tracker_compositor as tracker

    class ReadyPool:
        def __init__(self, **kwargs):
            assert kwargs["max_workers"] == 1

        def submit(self, fn, *args):
            job = Future()
            job.set_result(fn(*args))
            return job

    clock = [10.0]
    monkeypatch.setattr(tracker, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    enabled = mode != "0"
    if mode == "parallel":
        monkeypatch.setattr(live_eyewear, "ThreadPoolExecutor", ReadyPool, raising=False)
    monkeypatch.setenv("IMAGEGUARD_LIVE_RECHECK_LENSES", mode)
    frame, mesh, _ = _glasses(0, False)
    points = np.float32([[80, 74], [160, 74], [120, 92], [95, 120], [145, 120]])
    comp = FaceTrackerCompositor(fade_seconds=0)
    crop = np.full_like(frame, 120)
    comp.update(
        crop, points, face_crop=crop, crop_mat=np.eye(2, 3),
        crop_mask=np.ones(frame.shape[:2], np.float32),
    )

    def confirm():
        comp.composite(frame, points, mesh_landmarks=mesh - [9, 17], mesh_current=True)
        assert comp.last_decision["camera_lenses"]
        clock[0] += 0.05

    confirm()
    # Do not copy the previous eye or measure with the stale mesh.
    blink, _, _ = _glasses(0, True)
    blink = np.roll(blink, 6, axis=1)
    blink[74, 86] = (95, 49, 27)
    moved = points + np.float32([6, 0])
    shown, state = comp.composite(blink, moved, mesh_landmarks=mesh + 90, mesh_current=False)
    assert state == "pasted" and not comp.last_decision["mesh_current"]
    assert bool(comp.last_decision.get("camera_lenses")) == enabled
    if enabled:
        np.testing.assert_array_equal(shown[74, 86], blink[74, 86])
        np.testing.assert_array_equal(shown[74, 166], blink[74, 166])
    assert np.all(shown[139, 120] == 120)
    # Frame mesh-stale liên tiếp thứ 2 trong cùng max_gap_s kể từ lần xác nhận
    # lens thật vẫn phải giữ bảo vệ kính (trước đây last_decision.mesh_current
    # = False chặn nhánh recheck nên mắt/gọng model đè lên kính thật).
    shown2, state2 = comp.composite(blink, moved)
    assert state2 == "pasted"
    if enabled:
        assert comp.last_decision.get("camera_lenses") is True
        np.testing.assert_array_equal(shown2[74, 86], blink[74, 86])
        np.testing.assert_array_equal(shown2[74, 166], blink[74, 166])
    else:
        assert not comp.last_decision.get("camera_lenses")
    # Quá stale_recheck_gap_s kể từ lần xác nhận lens thật -> phải ngừng recheck.
    clock[0] += comp.eyewear.stale_recheck_gap_s + 0.02
    comp.composite(blink, moved)
    assert not comp.last_decision.get("camera_lenses")
    confirm()
    comp.composite(_glasses(0, True, bridge=False)[0], points)
    assert not comp.last_decision.get("camera_lenses")
    confirm()
    obscured = frame.copy()
    cv2.rectangle(obscured, (44, 70), (116, 160), (126, 99, 78), -1)
    comp.composite(obscured, points)
    assert not comp.last_decision.get("camera_lenses")
    confirm()
    comp.composite(frame, None)
    assert not comp.last_decision.get("camera_lenses")
    confirm()
    clock[0] += comp.eyewear.stale_recheck_gap_s + 0.02
    comp.composite(blink, moved)
    assert not comp.last_decision.get("camera_lenses")
    confirm()
    comp.composite(np.roll(frame, 28, axis=1), points + [28, 0])
    assert not comp.last_decision.get("camera_lenses")


def test_stale_lens_worker_miss_falls_back_to_sync_current_camera(monkeypatch):
    """Worker chưa xong dưới tải nặng: khung stale vẫn phải soi kính đồng bộ."""
    from concurrent.futures import Future

    from imageguard.evaluation import live_eyewear

    submitted = []

    class DelayedPool:
        def __init__(self, **kwargs):
            pass

        def submit(self, fn, *args, **kwargs):
            job = Future()
            submitted.append((job, args, kwargs))
            return job

        def shutdown(self, *, wait, cancel_futures):
            pass

    monkeypatch.setattr(live_eyewear, "ThreadPoolExecutor", DelayedPool)
    monkeypatch.setenv("IMAGEGUARD_LIVE_RECHECK_LENSES", "parallel")
    frame, mesh, _ = _glasses(0, False)
    points = np.float32([[80, 74], [160, 74], [120, 92], [95, 120], [145, 120]])
    comp = FaceTrackerCompositor(fade_seconds=0)
    try:
        crop = np.full_like(frame, 120)
        comp.update(
            crop, points, face_crop=crop, crop_mat=np.eye(2, 3),
            crop_mask=np.ones(frame.shape[:2], np.float32),
        )
        comp.composite(frame, points, mesh_landmarks=mesh - [9, 17], mesh_current=True)
        assert comp.last_decision["camera_lenses"] is True
        blink, _, _ = _glasses(0, True)
        blink = np.roll(blink, 6, axis=1)
        moved = points + np.float32([6, 0])
        shown, state = comp.composite(
            blink, moved, mesh_landmarks=mesh + 90, mesh_current=False,
        )
        assert state == "pasted" and not comp.last_decision["mesh_current"]
        assert comp.last_decision.get("camera_lenses") is True
        assert comp.last_decision.get("lens_recheck") is True
        assert submitted and comp._lens_worker is not None
        assert comp._lens_worker._cancel.is_set()  # bỏ job async đã lỡ hạn
        np.testing.assert_array_equal(shown[74, 86], blink[74, 86])
        np.testing.assert_array_equal(shown[74, 166], blink[74, 166])
    finally:
        comp.reset()


def test_live_glasses_keep_camera_eyes_consistent_on_exact_and_stale_frames(
    monkeypatch,
) -> None:
    """Tắt model eyes cho live: cả khung exact lẫn stale đều giữ mắt camera sau kính."""
    from imageguard.evaluation.face_mesh import EYE_CONTOURS

    monkeypatch.setenv("IMAGEGUARD_LIVE_RECHECK_LENSES", "1")
    frame, mesh, _ = _glasses(0, False)
    mesh -= [9, 17]
    theta = np.arange(16) * np.pi / 8
    for center, indices in zip((80, 160), EYE_CONTOURS, strict=True):
        mesh[list(indices)] = np.column_stack(
            (center - 14 * np.cos(theta), 74 + 5 * np.sin(theta))
        )
    points = np.float32([[80, 74], [160, 74], [120, 92], [95, 120], [145, 120]])
    crop = np.full_like(frame, 120)
    comp = FaceTrackerCompositor(fade_seconds=0, model_eyes=False)
    comp.update(
        crop, points, face_crop=crop, crop_mat=np.eye(2, 3),
        crop_mask=np.ones(frame.shape[:2], np.float32), generated_mesh=mesh,
    )
    exact, state = comp.composite(frame, points, mesh_landmarks=mesh, mesh_current=True)
    assert state == "pasted" and comp.last_decision["camera_lenses"]
    np.testing.assert_array_equal(exact[74, 80], frame[74, 80])
    np.testing.assert_array_equal(exact[74, 160], frame[74, 160])

    stale, state = comp.composite(frame, points, mesh_landmarks=mesh, mesh_current=False)
    assert state == "pasted"
    assert comp.last_decision.get("camera_lenses") is True
    assert comp.last_decision.get("lens_recheck") is True
    np.testing.assert_array_equal(stale[74, 80], frame[74, 80])
    np.testing.assert_array_equal(stale[74, 160], frame[74, 160])


def test_stale_lens_recheck_survives_one_failed_frame_and_stops_after_grace(
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    from imageguard.evaluation import tracker_compositor as tracker

    clock = [10.0]
    monkeypatch.setattr(tracker, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setenv("IMAGEGUARD_LIVE_RECHECK_LENSES", "1")
    frame, mesh, _ = _glasses(0, False)
    mesh -= [9, 17]
    points = np.float32([[80, 74], [160, 74], [120, 92], [95, 120], [145, 120]])
    crop = np.full_like(frame, 120)
    comp = FaceTrackerCompositor(fade_seconds=0)
    comp.update(
        crop, points, face_crop=crop, crop_mat=np.eye(2, 3),
        crop_mask=np.ones(frame.shape[:2], np.float32),
    )
    comp.composite(frame, points, mesh_landmarks=mesh, mesh_current=True)
    assert comp.last_decision["camera_lenses"] is True
    assert comp._lens_confirmed_eyes is not None

    results = iter([False, True])
    calls = []

    def flaky_recheck(camera, opacity, eyes, x0, y0, reference, config):
        calls.append(reference.copy())
        ok = next(results)
        if ok:
            opacity *= 0.5
        return ok

    monkeypatch.setattr(tracker, "recheck_lenses", flaky_recheck)
    stale_mesh = mesh + 90
    clock[0] += 0.05
    comp.composite(frame, points, mesh_landmarks=stale_mesh, mesh_current=False)
    assert not comp.last_decision.get("camera_lenses")
    # Khung stale kế tiếp vẫn recheck tiếp (không phụ thuộc last_decision) trong grace mới.
    clock[0] += 0.05
    comp.composite(frame, points, mesh_landmarks=stale_mesh, mesh_current=False)
    assert comp.last_decision.get("camera_lenses") is True
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[0], calls[1])
    np.testing.assert_array_equal(calls[0], points[:2])
    # Quá stale_recheck_gap_s kể từ xác nhận exact vẫn phải ngừng fail-closed.
    clock[0] += comp.eyewear.stale_recheck_gap_s
    comp.composite(frame, points, mesh_landmarks=stale_mesh, mesh_current=False)
    assert not comp.last_decision.get("camera_lenses")
    assert len(calls) == 2


@pytest.mark.parametrize("metric", [False, True])
def test_clear_lens_policy_follows_explicit_full_face_and_respects_override(metric):
    from imageguard.evaluation.live_eyewear import EyewearConfig

    default = FaceTrackerCompositor(coherent_3d_mode=metric)
    assert not default.eyewear.rim_only
    studio = FaceTrackerCompositor(full_face=True, coherent_3d_mode=metric)
    assert not studio.eyewear.rim_only
    rim_only = EyewearConfig(rim_only=True)
    override = FaceTrackerCompositor(full_face=True, coherent_3d_mode=metric, eyewear=rim_only)
    assert override.eyewear is rim_only
    assert override.eyewear.rim_only


@pytest.mark.parametrize("side", [80, 160])
@pytest.mark.parametrize("mode", ["1", "tracked"])
def test_full_face_does_not_paint_over_late_obstruction(monkeypatch, side, mode):
    monkeypatch.setenv("IMAGEGUARD_LIVE_RECHECK_LENSES", mode)
    frame, mesh, _ = _glasses(0, False)
    pts = np.float32([[80, 74], [160, 74], [120, 92], [95, 120], [145, 120]])
    crop = np.full_like(frame, 120)
    comp = FaceTrackerCompositor(fade_seconds=0, full_face=True)
    comp.update(crop, pts, face_crop=crop, crop_mat=np.eye(2, 3),
                crop_mask=np.ones(frame.shape[:2], np.float32))
    try:
        comp.composite(frame, pts, mesh_landmarks=mesh - [9, 17], mesh_current=True)
        assert comp.last_decision["camera_rim"]
        clear, _ = comp.composite(frame, pts)
        # Real lenses/rim stay from camera so a second generated rim cannot
        # appear inside a clear lens; the generated face fills around it.
        np.testing.assert_array_equal(clear[74, side], frame[74, side])
        assert comp.last_decision["rim_only"] is False
        cv2.rectangle(frame, (side - 36, 70), (side + 36, 160), (126, 99, 78), -1)
        covered, _ = comp.composite(frame, pts)
        np.testing.assert_array_equal(covered[90, side], frame[90, side])
        assert comp.last_decision["rim_only"] is False
    finally:
        comp.reset()


@pytest.mark.parametrize("pipeline", ["v1", "v2"])
@pytest.mark.parametrize("blink", [False, True])
def test_studio_default_generates_full_face_without_lens_overlay(
    monkeypatch, pipeline, blink,
):
    from types import SimpleNamespace

    from imageguard.evaluation.face_mesh import BROW_CONTOURS, EYE_CONTOURS
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", pipeline)
    monkeypatch.setenv("IMAGEGUARD_LIVE_RECHECK_LENSES", "1")
    dlg = SimpleNamespace(_live_comp=None, _live_pose_gate=None, _live_swap_eyes=False)
    comp = LiveDemoStudioDialog._live_compositor(dlg)
    assert not comp.eyewear.keep_lenses and not comp.eyewear.protect_rims
    frame, mesh, _ = _glasses(0, blink)
    mesh -= [9, 17]
    for x, eye, brow in zip((80, 160), EYE_CONTOURS, BROW_CONTOURS, strict=True):
        t = np.arange(16) * np.pi / 8
        mesh[list(eye)] = np.column_stack((x - 14 * np.cos(t), 74 + (0.3 if blink else 5) * np.sin(t)))
        t = np.arange(10) * np.pi / 5
        mesh[list(brow)] = np.column_stack((x - 17 * np.cos(t), 37 + 4 * np.sin(t)))
    points = np.float32([[80, 74], [160, 74], [120, 92], [95, 120], [145, 120]])
    crop = np.full_like(frame, (25, 90, 180))
    # Default lets the generated face keep its own glasses/eyes (no second rim).
    cv2.line(crop, (70, 102), (90, 102), (10, 10, 10), 1)
    comp._live_relight = False
    comp.update(
        crop, points, face_crop=crop, crop_mat=np.eye(2, 3),
        crop_mask=np.ones(frame.shape[:2], np.float32), generated_mesh=mesh,
    )
    for current in (True, False):
        out, state = comp.composite(frame, points, mesh_landmarks=mesh, mesh_current=current)
        assert state == "pasted"
        assert not comp.last_decision.get("camera_rim")
        assert comp.last_decision.get("camera_lenses") is None
        if current and not blink:
            assert all(a > 0.90 for a in comp.last_decision["eye_alpha"])
        for x in (80, 160):
            for y in (74, 86):
                np.testing.assert_array_equal(out[y, x], crop[y, x])
            np.testing.assert_array_equal(out[37, x], crop[37, x])
            np.testing.assert_array_equal(out[107, x], crop[107, x])
        np.testing.assert_array_equal(out[68, 120], crop[68, 120])
        np.testing.assert_array_equal(out[102, 80], crop[102, 80])


def test_studio_v1_keeps_full_face_without_aperture_replacement(monkeypatch, qtbot, tmp_path) -> None:
    from imageguard.core.config import load_thresholds
    from imageguard.services.analysis_service import AnalysisService
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v1")
    monkeypatch.setenv("IMAGEGUARD_LIVE_SWAP_EYES", "0")
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(AnalysisService(load_thresholds()), out_dir=tmp_path)
    qtbot.addWidget(dlg)
    try:
        comp = dlg._live_compositor()
        assert comp.full_face and not comp.eyewear.rim_only
        assert not comp.eyewear.keep_lenses and not comp.eyewear.protect_rims
        assert comp._model_eyes is False
        assert comp.eyewear.stale_recheck_gap_s >= 1.0
    finally:
        dlg.close()


def test_studio_default_keeps_real_lenses_unless_generated_eyes_enabled(
    monkeypatch, qtbot, tmp_path,
) -> None:
    from PySide6.QtCore import QSettings

    from imageguard.core.config import load_thresholds
    from imageguard.services.analysis_service import AnalysisService
    from imageguard.ui.widgets import camera_utils
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    prefs = QSettings(str(tmp_path / "lens-default.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(camera_utils, "_settings", lambda: prefs)
    monkeypatch.delenv("IMAGEGUARD_LIVE_SWAP_EYES", raising=False)
    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v1")
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(AnalysisService(load_thresholds()), out_dir=tmp_path)
    qtbot.addWidget(dlg)
    try:
        assert dlg._live_swap_eyes is False
        assert not dlg.chk_swap_eyes.isChecked()
        comp = dlg._live_compositor()
        assert comp.full_face and not comp.eyewear.rim_only
        assert not comp.eyewear.keep_lenses and not comp.eyewear.protect_rims
        # Turning the option on opts into keeping the real camera rim with
        # generated eyes; toggling drops the stale compositor.
        dlg.chk_swap_eyes.setChecked(True)
        assert dlg._live_swap_eyes is True
        enabled = dlg._live_compositor()
        assert enabled is not comp
        assert enabled.full_face and enabled.eyewear.rim_only
        assert enabled.eyewear.keep_lenses and enabled.eyewear.protect_rims
    finally:
        dlg.close()
    monkeypatch.setenv("IMAGEGUARD_LIVE_SWAP_EYES", "1")
    dlg2 = LiveDemoStudioDialog(AnalysisService(load_thresholds()), out_dir=tmp_path)
    qtbot.addWidget(dlg2)
    try:
        assert dlg2._live_swap_eyes is True
        assert dlg2.chk_swap_eyes.isChecked()
        assert dlg2._live_compositor().eyewear.rim_only is True
    finally:
        dlg2.close()


def test_parallel_lens_check_never_queues_or_consumes_an_old_frame(monkeypatch):
    from concurrent.futures import Future

    from imageguard.evaluation import live_eyewear as eyewear

    submitted = []

    class DelayedPool:
        def __init__(self, **kwargs):
            pass

        def submit(self, fn, *args):
            job = Future()
            submitted.append((job, args))
            return job

        def shutdown(self, *, wait, cancel_futures):
            assert not wait and cancel_futures

    monkeypatch.delenv("IMAGEGUARD_LIVE_RECHECK_LENSES", raising=False)
    monkeypatch.setattr(eyewear, "ThreadPoolExecutor", DelayedPool)
    comp = FaceTrackerCompositor(parallel_lenses=True)
    assert comp.eyewear.parallel_recheck
    assert comp.eyewear.parallel_tracked
    assert not FaceTrackerCompositor().eyewear.parallel_recheck
    monkeypatch.setenv("IMAGEGUARD_LIVE_RECHECK_LENSES", "0")
    assert not FaceTrackerCompositor(parallel_lenses=True).eyewear.parallel_recheck
    worker = eyewear.LensWorker()
    comp._lens_worker = worker
    frame = np.full((12, 20, 3), 127, np.uint8)
    eyes = np.float32([[5, 4], [12, 4]])
    args = frame, eyes, 10, 20, eyes, comp.eyewear
    old = worker.start(*args)
    frame[:] = 35
    assert np.all(submitted[0][1][0] == 127)
    mask = np.ones((4, 6), np.float32)
    assert not old.apply_ready(mask, 13, 22)
    assert worker.start(*args) is None and len(submitted) == 1
    old.job.set_result((np.zeros(frame.shape[:2], np.float32), eyewear.LensMatch.CLEAR))
    current = worker.start(*args)
    assert not current.apply_ready(mask, 13, 22)
    assert np.all(mask == 1)
    support = np.ones(frame.shape[:2], np.float32)
    support[3, 5] = 0
    current.job.set_result((support, eyewear.LensMatch.OBSTRUCTED))
    assert current.apply_ready(mask, 13, 22) == eyewear.LensMatch.OBSTRUCTED
    np.testing.assert_array_equal(mask, support[2:6, 3:9])
    failed = worker.start(*args)
    failed.job.set_exception(cv2.error("lens"))
    assert not failed.apply_ready(mask, 13, 22)
    comp.reset()
    assert comp._lens_worker is None


def test_tracked_lenses_ready_late_or_failed_preserve_identical_camera_pixels(monkeypatch):
    from concurrent.futures import Future

    from imageguard.evaluation import live_eyewear as eyewear

    frame, mesh, _ = _glasses(0, True)
    mesh[168] = (141, 85)
    mesh[6] = (141, 99)
    frame = frame[:, 24:]
    original = np.random.default_rng(114).random(frame.shape[:2], dtype=np.float32)
    expected = original.copy()
    assert protect_dark_rims(frame, expected, mesh, 33, 17, keep_lenses=True)
    late, failed, cancelled = Future(), Future(), Future()
    failed.set_exception(cv2.error("test"))
    cancelled.cancel()
    for pending in (late, failed, cancelled):
        got = original.copy()
        assert protect_dark_rims(frame, got, mesh, 33, 17, keep_lenses=True, pending=pending)
        np.testing.assert_array_equal(got, expected)

    worker = eyewear.LensWorker()
    try:
        ready = worker.track(frame, mesh, 33, 17, eyewear.EyewearConfig())
        assert len(ready.result(timeout=3)) == 2
        monkeypatch.setattr(eyewear, "_tracked_layers", lambda *args: pytest.fail("duplicate check"))
        got = original.copy()
        assert protect_dark_rims(frame, got, mesh, 33, 17, keep_lenses=True, pending=ready)
        np.testing.assert_array_equal(got, expected)
    finally:
        worker.close()


@pytest.mark.parametrize("enabled", [True, False])
def test_vertical_blur_requires_recent_glasses_and_current_sidewalls(monkeypatch, enabled):
    from types import SimpleNamespace

    from imageguard.evaluation import tracker_compositor as tracker

    clock = [10.0]
    monkeypatch.setattr(tracker, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setenv("IMAGEGUARD_LIVE_BLURRED_RIMS", str(int(enabled)))
    frame, mesh, _ = _glasses(0, False)
    mesh = mesh - [9, 17]
    points = np.float32([[80, 74], [160, 74], [120, 92], [95, 120], [145, 120]])
    crop = np.full_like(frame, 120)
    comp = FaceTrackerCompositor(fade_seconds=0)
    comp.update(
        crop, points, face_crop=crop, crop_mat=np.eye(2, 3),
        crop_mask=np.ones(frame.shape[:2], np.float32),
    )

    def show(image):
        shown, state = comp.composite(image, points, mesh_landmarks=mesh, mesh_current=True)
        assert state == "pasted"
        return shown, bool(comp.last_decision.get("camera_lenses"))

    # Vertical motion wipes out both lower rims while leaving the four
    # sidewalls and a short bridge. The new pupil must come from this image.
    blurred = np.full_like(frame, 170)
    for x in (46, 114, 126, 194):
        cv2.line(blurred, (x, 50), (x, 105), (48, 48, 48), 4)
    blurred = cv2.blur(blurred, (1, 27))
    cv2.line(blurred, (114, 69), (126, 69), (40, 40, 40), 4)
    blurred[74, 80] = (33, 53, 71)
    assert not show(blurred)[1]
    assert show(frame)[1]
    clock[0] += 0.05
    shown, protected = show(blurred)
    assert protected == enabled
    if enabled:
        np.testing.assert_array_equal(shown[74, 80], blurred[74, 80])
        assert np.all(shown[140, 120] == 120)
    clock[0] += 0.05
    assert show(blurred)[1] == enabled
    clock[0] += 0.09
    assert not show(blurred)[1]
    assert show(frame)[1]
    for x in (46, 114, 126, 194):
        assert show(frame)[1]
        missing = blurred.copy()
        missing[76:121, x - 5 : x + 6] = 170
        assert not show(missing)[1]
    assert show(frame)[1]
    missing_bridge = blurred.copy()
    missing_bridge[55:88, 111:130] = 170
    assert not show(missing_bridge)[1]
    assert show(frame)[1]
    assert not show(np.full_like(frame, 170))[1]


@pytest.mark.parametrize("direction", [-1, 1])
def test_profile_needs_recent_glasses_and_visible_arm(monkeypatch, direction):
    from types import SimpleNamespace

    from imageguard.evaluation import tracker_compositor as tracker

    clock = [10.0]
    monkeypatch.setattr(tracker, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    frame, mesh, _ = _glasses(0, False)
    mesh = mesh - [9, 17]
    mesh[[168, 6]] = [[120 + direction * 20, 68], [120 + direction * 22, 84]]
    points = np.float32([[80, 74], [160, 74], [120, 92], [95, 120], [145, 120]])
    profile = np.full_like(frame, 170)
    for a, b in [
        ((67, 63), (67, 104)), ((122, 61), (122, 113)),
        ((122, 113), (178, 113)), ((155, 64), (228, 54)),
    ]:
        cv2.line(profile, a, b, (30, 30, 30), 4)
    profile[74, 160] = [34, 58, 75]
    missing = profile.copy()
    missing[45:68, 155:] = 170
    if direction > 0:
        profile, missing = cv2.flip(profile, 1), cv2.flip(missing, 1)
    crop = np.full_like(frame, 120)
    for enabled in (True, False):
        monkeypatch.setenv("IMAGEGUARD_LIVE_PROFILE_RIMS", str(int(enabled)))
        comp = FaceTrackerCompositor(fade_seconds=0)
        comp.update(
            crop, points, face_crop=crop, crop_mat=np.eye(2, 3),
            crop_mask=np.ones(frame.shape[:2], np.float32),
        )

        def show(image, comp=comp):
            shown, state = comp.composite(image, points, mesh_landmarks=mesh, mesh_current=True)
            assert state == "pasted"
            return shown, bool(comp.last_decision.get("camera_lenses"))

        assert not show(profile)[1]
        assert show(frame)[1]
        assert not show(missing)[1]
        clock[0] += 0.4
        shown, protected = show(profile)
        assert protected == enabled
        if enabled:
            np.testing.assert_array_equal(shown[74, 80:161], profile[74, 80:161])
            assert np.all(shown[140, 120] == 120)
        clock[0] += 0.12
        assert not show(profile)[1]


def test_compact_lens_hull_matches_all_pixels_and_bounds_work(monkeypatch):
    from imageguard.evaluation.live_eyewear import _lens_support

    rng = np.random.default_rng(843)
    rim = np.zeros((104, 184), np.float32)
    rim[10:93, 6:178] = rng.uniform(0.0, 1.0, size=(83, 172))
    rim[32:39] = 0
    rim[40] = 0
    rim[40, [6, 177]] = 1
    original = cv2.convexHull
    sizes = []

    def record(points):
        sizes.append(len(points))
        return original(points)

    monkeypatch.setattr(cv2, "convexHull", record)
    for shift in (0, 17, -19):
        reference = _lens_support(rim, shift, compact=False)
        sizes.clear()
        actual = _lens_support(rim, shift)
        assert len(sizes) == 2 and max(sizes) <= 2 * rim.shape[0] + 25
        np.testing.assert_array_equal(actual, reference)

    monkeypatch.setenv("IMAGEGUARD_LIVE_COMPACT_LENSES", "0")
    assert not FaceTrackerCompositor().eyewear.compact_lenses
    monkeypatch.delenv("IMAGEGUARD_LIVE_RECHECK_LENSES", raising=False)
    assert not FaceTrackerCompositor().eyewear.recheck_lenses
