"""A closed camera reference must not stretch one texture row over an open eye."""

import cv2
import numpy as np
import pytest

from imageguard.evaluation.face_mesh import BROW_CONTOURS, EYE_CONTOURS
from imageguard.evaluation.live_eye_texture import (
    _brow_offset,
    _collapsed,
    align_reopening_eyes,
    recover_eye_texture,
    stabilize_brows,
    sync_closed_lids,
)
from imageguard.evaluation.tracker_compositor import FaceTrackerCompositor


@pytest.mark.parametrize("row", [7, 8, 92])
def test_clipped_brow_does_not_sample_texture_corner(row):
    grid = np.indices((100, 100), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
    alpha = np.ones(grid.shape[:2], np.float32)
    texture = np.full((100, 100, 3), 170, np.uint8)
    texture[row - 1:row + 2] = 30
    texture[0, 0] = 0
    arch = np.float32([(x, row) for x in range(25, 76, 12)])
    assert _brow_offset(grid, alpha, texture, arch, np.float32([0, 1]), 100) is None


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


@pytest.mark.parametrize("side", [0, 1])
def test_brow_ends_do_not_rock_around_a_still_center(side):
    frame, mesh, _ = _scene()
    base = np.indices(frame.shape[:2], dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
    center = (80, 160)[side]
    alpha = np.ones(frame.shape[:2], np.float32)
    cols = np.arange(center - 24, center + 25, 12)
    ids = list(BROW_CONTOURS[side])
    mesh[ids] = np.column_stack((np.r_[cols, cols[::-1]], np.repeat([55, 49], 5)))

    def render(tilt, history, lift=0):
        grid = base.copy()
        texture = np.full_like(frame, 180)
        cv2.line(texture, (center - 21, 52 - lift - tilt), (center + 21, 52 - lift + tilt),
                 (25, 25, 25), 3, cv2.LINE_AA)
        live = mesh.copy()
        live[ids, 1] -= lift
        updated = stabilize_brows(grid, alpha, texture, live, np.eye(2, 3), (0, 0), 80, history, 0)
        np.testing.assert_array_equal(grid[63:], base[63:])
        np.testing.assert_array_equal(grid[:, :center - 35], base[:, :center - 35])
        np.testing.assert_array_equal(grid[:, center + 36:], base[:, center + 36:])
        sampled = cv2.remap(texture, grid, None, cv2.INTER_CUBIC)
        ink = np.maximum(180.0 - sampled[40:62, :, 0], 0)
        centers = np.arange(40, 62) @ ink / np.maximum(ink.sum(axis=0), 1)
        return updated, centers[[center - 10, center, center + 10]]

    history, first = render(0, {})
    for tilt in (2, -2, 2, -2):
        history, measured = render(tilt, history)
        np.testing.assert_allclose(measured, first, atol=0.58)
    # A real brow lift releases both corrections on this frame.
    _, lifted = render(2, history, lift=5)
    np.testing.assert_allclose(lifted, render(2, {}, lift=5)[1], atol=0.01)
    # Raising just the outer end can have a small mean lift. A stale
    # offset must not pull the whole stroke down on that frame either.
    up = mesh.copy()
    outer = np.linspace(5, 0, 5) if side == 0 else np.linspace(0, 5, 5)
    up[ids, 1] -= np.r_[outer, outer[::-1]]
    grid = base.copy()
    texture = np.full_like(frame, 180)
    pts = np.column_stack((cols, 53 - outer)).astype(np.int32)
    cv2.polylines(texture, [pts], False, (25, 25, 25), 3, cv2.LINE_AA)
    updated = stabilize_brows(grid, alpha, texture, up, np.eye(2, 3), (0, 0), 80, history, 0)
    assert side in updated
    np.testing.assert_array_equal(grid, base)
    alpha[42:60, center - 18:center] = 0
    assert not render(2, history)[0]


@pytest.mark.parametrize("metric", [False, True])
@pytest.mark.parametrize("closed", [(0,), (1,), (0, 1)])
def test_studio_lid_closes_over_previous_iris_then_reopens(metric, closed):
    from dataclasses import replace

    frame, opened, pts = _scene()
    texture = np.full_like(frame, (96, 127, 158))
    for x in (80, 160):
        cv2.ellipse(texture, (x, 74), (12, 5), 0, 0, 360, (219, 227, 231), -1)
        cv2.circle(texture, (x, 73), 4, (15, 23, 30), -1)
    comp = FaceTrackerCompositor(fade_seconds=0, full_face=True, coherent_3d_mode=metric)
    comp.eyewear = replace(comp.eyewear, rim_only=True)
    comp.update(
        texture, pts, face_crop=texture, crop_mat=np.eye(2, 3),
        crop_mask=np.ones(frame.shape[:2], np.float32), generated_mesh=opened,
    )
    original, _ = comp.composite(frame, pts, mesh_landmarks=opened, mesh_current=True)
    now = opened.copy()
    blink = frame.copy()
    for side in closed:
        x = (80, 160)[side]
        now[list(EYE_CONTOURS[side]), 1] = 74 + 0.4 * np.sin(np.arange(16) * np.pi / 8)
        cv2.line(blink, (x - 12, 74), (x + 12, 74), (96, 96, 96), 1)
    for _ in range(2):
        shown, state = comp.composite(blink, pts, mesh_landmarks=now, mesh_current=True)
        assert state == "pasted" and comp.last_decision["rim_only"]
        for side, x in enumerate((80, 160)):
            if side in closed:
                # No pupil or white sclera above the closed lash. The lid
                # follows the camera's line while keeping the generated colour.
                strip = shown[71, x - 8:x + 9].astype(float)
                assert np.max(np.ptp(strip, axis=0)) < 10
                assert 90 <= strip[:, 0].mean() <= 108
                assert strip[:, 2].mean() - strip[:, 0].mean() > 40
                assert int(shown[71, x, 1]) - int(shown[74, x, 1]) > 42
            else:
                np.testing.assert_array_equal(shown[65:84, x - 15:x + 16], original[65:84, x - 15:x + 16])
            np.testing.assert_array_equal(shown[45, x], original[45, x])
        np.testing.assert_array_equal(shown[96:], original[96:])
    reopened, _ = comp.composite(frame, pts, mesh_landmarks=opened, mesh_current=True)
    np.testing.assert_array_equal(reopened, original)
    comp.reset()


@pytest.mark.parametrize("roll", [-21, 0, 21])
def test_studio_lid_respects_roll_roi_and_occlusion(roll):
    camera, generated, _ = _scene()
    observed = generated.copy()
    observed[list(EYE_CONTOURS[0]), 1] = 74.0
    face = np.full_like(camera, (98, 122, 143))
    cv2.circle(face, (80, 74), 6, (15, 15, 15), -1)
    cv2.line(camera, (69, 74), (91, 74), (75, 75, 75), 1)
    matrix = cv2.getRotationMatrix2D((80, 74), roll, 1)
    viewed = cv2.warpAffine(camera, matrix, camera.shape[1::-1])
    current = cv2.transform(observed[None], matrix)[0]
    area = np.s_[40:117, 35:125]
    alpha = np.ones(camera.shape[:2], np.float32)
    alpha[70:75, 75:79] = 0.0
    original = face.copy()
    mask = alpha.copy()
    assert sync_closed_lids(
        face[area], viewed[area], alpha[area], current, generated, 35, 40, 80, clear_lenses=True,
    ) == 1
    np.testing.assert_array_equal(alpha, mask)
    np.testing.assert_array_equal(face[alpha == 0], original[alpha == 0])
    np.testing.assert_array_equal(face[40:48], original[40:48])
    assert face[74, 80, 1] + 35 < face[78, 80, 1]


def test_lid_blend_bounds_preserve_tone_and_rounding(monkeypatch):
    """A large closed eye needs the outer skin ring, but only blends the inner lid."""
    rng = np.random.default_rng(301)
    face = rng.integers(30, 205, (162, 194, 3), dtype=np.uint8)
    camera = rng.integers(0, 256, face.shape, dtype=np.uint8)
    alpha = np.ones(face.shape[:2], np.float32)
    alpha[70:74] = 0.0  # glasses rim
    alpha[74:82, 99:111] = 0.5
    mesh = np.zeros((478, 2), np.float32)
    indices = list(EYE_CONTOURS[0])
    mesh[indices, 0] = 97 - 30 * np.cos(np.arange(16) * np.pi / 8)
    mesh[indices, 1] = 80

    # Full-resolution reference, including the part outside the blend.
    y, x = np.indices(alpha.shape, dtype=np.float32)
    r2 = ((x - 97) / 42) ** 2 + ((y - 80) / 24) ** 2
    ring = (r2 >= 0.90) & (r2 <= 1.40) & (alpha > 0.65)
    gray = cv2.cvtColor(camera, cv2.COLOR_BGR2GRAY).astype(np.float32)
    tone = np.median(face[ring].astype(np.float32) - gray[ring, None], axis=0)
    lid = np.clip(gray[..., None] + tone, 0, 255)
    weight = np.clip((1.0 - r2) / 0.45, 0, 1) * np.clip((alpha - 0.35) / 0.30, 0, 1)
    expected = np.rint(face + weight[..., None] * (lid - face)).astype(np.uint8)

    rounded = []
    rounding = np.rint

    def measure(values, *args, **kwargs):
        if values.ndim == 3:
            rounded.append(values.shape[:2])
        return rounding(values, *args, **kwargs)

    monkeypatch.setattr(np, "rint", measure)
    area = np.s_[22:142, 38:155]
    assert sync_closed_lids(
        face[area], camera[area], alpha[area], mesh, None, 38, 22, 150, clear_lenses=True,
    ) == 1
    np.testing.assert_array_equal(face, expected)
    assert rounded and all(h <= 47 and w <= 83 for h, w in rounded)


@pytest.mark.parametrize("side", [0, 1])
def test_small_lid_covers_lower_iris_without_painting_over_the_rim(side):
    camera, mesh, _ = _scene()
    ids = list(EYE_CONTOURS[side])
    x = (80, 160)[side]
    mesh[ids, 0] = x + (mesh[ids, 0] - x) * (20 / 28)
    mesh[ids, 1] = 74
    face = np.full_like(camera, (98, 122, 143))
    face[81:84, x - 3:x + 4] = 15
    camera[74, x - 8:x + 9] = 145
    alpha = np.ones(camera.shape[:2], np.float32)
    alpha[81, x - 3:x] = 0
    camera[84:87, x - 19:x + 20] = 20
    alpha[84:87, x - 19:x + 20] = 0
    original = face.copy()
    assert sync_closed_lids(face, camera, alpha, mesh, None, 0, 0, 80, clear_lenses=True) == 1
    assert int(face[82, x, 1]) > 110
    assert 30 <= int(face[72, x, 1]) - int(face[74, x, 1]) <= 45
    np.testing.assert_array_equal(face[alpha == 0], original[alpha == 0])
    np.testing.assert_array_equal(face[88:], original[88:])
    other = np.s_[:, 120:] if side == 0 else np.s_[:, :120]
    np.testing.assert_array_equal(face[other], original[other])


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("angle", [-22, 0, 22])
def test_stable_squint_keeps_the_generated_iris_until_a_real_blink(side, angle):
    camera, current, _ = _scene()
    x = (80, 160)[side]
    ids = list(EYE_CONTOURS[side])
    current[ids, 1] = 74 + (current[ids, 1] - 74) * 0.38
    generated = current.copy()
    generated[ids, 1] = 74 + (generated[ids, 1] - 74) * 1.3
    turn = cv2.getRotationMatrix2D((x, 74), angle, 1.0)
    current = cv2.transform(current[None], turn)[0]
    # The crop can have a different scale and position from the frame.
    reference = current * 0.7 + np.float32([7, 3])
    alpha = np.ones(camera.shape[:2], np.float32)
    original = np.full_like(camera, (98, 122, 143))
    cv2.circle(original, (x, 74), 2, (14, 25, 32), -1)
    face = original.copy()
    sync_closed_lids(face, camera, alpha, current, generated, 0, 0, 80, clear_lenses=True, reference=reference)
    np.testing.assert_array_equal(face, original)

    current[ids[3:6]] = current[ids[11:14][::-1]]
    sync_closed_lids(face, camera, alpha, current, generated, 0, 0, 80, clear_lenses=True, reference=reference)
    assert face[74, x, 1] > 100
    np.testing.assert_array_equal(face[:, 120:] if side == 0 else face[:, :120],
                                  original[:, 120:] if side == 0 else original[:, :120])


@pytest.mark.parametrize("case", ["closing", "open_donor", "invalid", "incomplete"])
def test_squint_does_not_expose_a_stale_pupil(case):
    camera, current, _ = _scene()
    ids = list(EYE_CONTOURS[0])
    current[ids, 1] = 74 + (current[ids, 1] - 74) * 0.35
    reference = current.copy()
    generated = current.copy()
    generated[ids, 1] = 74 + (generated[ids, 1] - 74) * 1.4
    if case == "closing":
        reference[ids, 1] = 74 + (reference[ids, 1] - 74) * 1.6
    elif case == "open_donor":
        generated[ids, 1] = 74 + (generated[ids, 1] - 74) * 1.8
    elif case == "invalid":
        reference[ids[4]] = np.nan
    else:
        reference = reference[:68]
    alpha = np.ones(camera.shape[:2], np.float32)
    original = np.full_like(camera, (98, 122, 143))
    cv2.circle(original, (80, 74), 2, (14, 25, 32), -1)
    expected = original.copy()
    sync_closed_lids(expected, camera, alpha, current, generated, 0, 0, 80, clear_lenses=True)
    sync_closed_lids(original, camera, alpha, current, generated, 0, 0, 80, clear_lenses=True, reference=reference)
    assert original[74, 80, 1] > 90
    np.testing.assert_array_equal(original, expected)


@pytest.mark.parametrize("side", [0, 1])
def test_small_lid_at_three_pixel_aperture_hides_stale_pupil(side):
    camera, mesh, _ = _scene()
    x = (80, 160)[side]
    ids = list(EYE_CONTOURS[side])
    mesh[ids] = (mesh[ids] - (x, 74)) * (22 / 28, 0.30) + (x, 74)
    camera[74, x - 8:x + 9] = 110
    alpha = np.ones(camera.shape[:2], np.float32)
    face = np.full_like(camera, (98, 122, 143))
    face[71:77, x - 2:x + 3] = 15
    old = face.copy()
    assert sync_closed_lids(face, camera, alpha, mesh, None, 0, 0, 80, clear_lenses=True) == 1
    assert face[72, x, 1] > 110
    assert int(face[72, x, 1]) - int(face[74, x, 1]) > 45
    other = np.s_[:, 120:] if side == 0 else np.s_[:, :120]
    np.testing.assert_array_equal(face[other], old[other])
    # A small but open eye must still use the generated pupil.
    mesh[ids, 1] = 74 + (mesh[ids, 1] - 74) * 1.5
    reopened = old.copy()
    assert sync_closed_lids(reopened, camera, alpha, mesh, None, 0, 0, 80, clear_lenses=True) == 0
    np.testing.assert_array_equal(reopened, old)


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("roll", [-22, 0, 22])
def test_closed_lid_removes_lower_shadow_of_wide_generated_eye(side, roll):
    camera, generated, _ = _scene()
    x = (80, 160)[side]
    ids = list(EYE_CONTOURS[side])
    generated[ids] = (generated[ids] - (x, 74)) * (36 / 28) + (x, 74)
    current = generated.copy()
    current[ids, 1] = 74
    matrix = cv2.getRotationMatrix2D((x, 74), roll, 1)
    current = cv2.transform(current[None], matrix)[0]
    # Three points on the old lower edge, one covered by the real rim.
    points = np.float32([[x - 2, 89], [x + 2, 89], [x, 90], [x, 58], [x, 99]])
    lower, rim, edge, above, below = np.rint(cv2.transform(points[None], matrix)[0]).astype(int)[:, ::-1]
    face = np.full_like(camera, (98, 122, 143))
    for point in (lower, rim, edge, above, below):
        face[tuple(point)] = 15
    alpha = np.ones(face.shape[:2], np.float32)
    alpha[tuple(rim)] = 0
    old = face.copy()
    # Without evidence of an open generated eye, keep the narrower support.
    narrow = face.copy()
    assert sync_closed_lids(narrow, camera, alpha, current, current, 0, 0, 80, clear_lenses=True) == 1
    np.testing.assert_array_equal(narrow[tuple(edge)], old[tuple(edge)])
    assert sync_closed_lids(face, camera, alpha, current, generated, 0, 0, 80, clear_lenses=True) == 1
    for point in (lower, edge):
        assert face[tuple(point)][1] > 110
    for point in (rim, above, below):
        np.testing.assert_array_equal(face[tuple(point)], old[tuple(point)])
    other = np.s_[:, 120:] if side == 0 else np.s_[:, :120]
    np.testing.assert_array_equal(face[other], old[other])


@pytest.mark.parametrize("case", ["invalid", "occluded", "open", "single_point", "wrong_location"])
def test_studio_lid_requires_visible_current_closure(case):
    camera, mesh, _ = _scene()
    face = np.full_like(camera, 80)
    original = face.copy()
    alpha = np.ones(face.shape[:2], np.float32)
    ids = list(EYE_CONTOURS[1])
    if case != "open":
        mesh[ids, 1] = 74
    if case == "invalid":
        mesh[ids[1], 1] = np.nan
    if case == "occluded":
        alpha[:, 120:] = 0
    if case == "single_point":
        mesh[[ids[3], ids[5], ids[13], ids[11]], 1] = [79, 79, 69, 69]
    if case == "wrong_location":
        mesh[ids[4], :] = (0, 0)
    assert sync_closed_lids(face, camera, alpha, mesh, None, 0, 0, 80, clear_lenses=True) == 0
    np.testing.assert_array_equal(face, original)


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("roll", [-25, 0, 25])
def test_iris_focus_centres_open_pupil_before_sampling_without_changing_the_rim(side, roll):
    from imageguard.evaluation import live_eye_texture as et
    from imageguard.evaluation.face_mesh import IRIS_CENTERS

    frame, mesh, _ = _scene()
    x = (80, 160)[side]
    mesh[list(IRIS_CENTERS)] = (80, 74), (160, 74)
    donor = mesh.copy()
    donor[IRIS_CENTERS[side], 0] += 2.0
    rotation = cv2.getRotationMatrix2D((x, 74), roll, 1)
    mesh, donor = cv2.transform(np.stack((mesh, donor)), rotation)
    left, top = 18, 31
    alpha = np.ones((95, 196), np.float32)
    alpha[:20] = 0
    original = np.stack(np.indices(alpha.shape, dtype=np.float32)[::-1], axis=-1) + np.float32((left, top))
    uv = original.copy()
    assert et.align_visible_irises(uv, alpha, mesh, donor, left, top, 80, frame.shape[:2]) == 1
    target = donor[IRIS_CENTERS[side]]
    assert np.linalg.norm(uv[74 - top, x - left] - target) < 0.35
    # The centre translates as a disk. Stretching a single row blurs the pupil.
    cy, cx = 74 - top, x - left
    region = np.s_[cy - 2:cy + 3, cx - 2:cx + 3]
    shift = uv[region] - original[region]
    assert np.max(np.ptp(shift, axis=(0, 1))) < 0.01
    same = np.linalg.norm(original - (x, 74), axis=2) >= 14
    np.testing.assert_array_equal(uv[same], original[same])
    assert et._positive_cells(uv)


@pytest.mark.parametrize("case", [
    "shut", "donor_shut", "aligned", "missing", "occluded", "edge", "outside", "invalid", "fold", "inverted",
])
def test_iris_focus_skips_untrusted_or_aligned_eye(case):
    from imageguard.evaluation import live_eye_texture as et

    frame, mesh, _ = _scene()
    mesh[468] = (80, 74)
    donor = mesh.copy()
    donor[468] = (82, 74)
    alpha = np.ones(frame.shape[:2], np.float32)
    uv = np.stack(np.indices(alpha.shape, dtype=np.float32)[::-1], axis=-1)
    ids = list(EYE_CONTOURS[0])
    if case == "shut":
        mesh[ids, 1] = 74
    elif case == "donor_shut":
        donor[ids, 1] = 74
    elif case == "aligned":
        uv[:, :, 0] += 2
    elif case == "missing":
        donor = donor[:468]
    elif case == "occluded":
        alpha[74, 80] = 0.0
    elif case == "edge":
        uv = uv[:, :86]
        alpha = alpha[:, :86]
    elif case == "outside":
        donor[468, 0] += 6
    elif case == "invalid":
        mesh[ids[2], 0] = np.nan
    elif case == "fold":
        uv[74, 84, 0] -= 5
    elif case == "inverted":
        donor[ids, 1] = 148 - donor[ids, 1]
    before = uv.copy()
    assert et.align_visible_irises(uv, alpha, mesh, donor, 0, 0, 80, frame.shape[:2]) == 0
    np.testing.assert_array_equal(uv, before)


@pytest.mark.parametrize("metric", [False, True])
def test_iris_focus_studio_uses_current_eye_only(metric, monkeypatch):
    from dataclasses import replace

    camera, mesh, pts = _scene()
    mesh[468] = 80, 74
    generated = mesh.copy()
    generated[468] = 82, 74
    crop = np.full_like(camera, 174)
    cv2.circle(crop, (82, 74), 3, (36, 42, 52), -1)
    crop = cv2.GaussianBlur(crop, (5, 5), 1)
    comp = FaceTrackerCompositor(fade_seconds=0, full_face=True, coherent_3d_mode=metric)
    comp.eyewear = replace(comp.eyewear, rim_only=True)
    monkeypatch.setattr(comp, "_live_motion_maps", lambda *a, **kw: None)
    comp.update(
        crop, pts, face_crop=crop, crop_mat=np.eye(2, 3),
        crop_mask=np.ones(camera.shape[:2], np.float32), mesh_landmarks=mesh,
        generated_mesh=generated, crop_fit_offsets=np.zeros((*camera.shape[:2], 2), np.float32),
    )
    try:
        shown, state = comp.composite(camera, pts, mesh_landmarks=mesh, mesh_current=True)
        assert state == "pasted"
        line = np.maximum(160.0 - shown[74, 72:90, 1], 0)
        center = np.average(np.arange(72, 90), weights=line)
        assert abs(center - 80) < 0.6
        assert comp.last_decision["aligned_irises"] == 1
        comp.composite(camera, pts, mesh_landmarks=mesh, mesh_current=False)
        assert not comp.last_decision.get("aligned_irises")
    finally:
        comp.reset()


@pytest.mark.parametrize("roll", [-28, 0, 28])
def test_iris_opening_sign_and_visibility_while_rolling(roll):
    from imageguard.evaluation import face_mesh as fm

    _, mesh, _ = _scene()
    mesh[468] = 80, 74
    rotate = cv2.getRotationMatrix2D((80, 74), roll, 1)
    mesh = cv2.transform(mesh[None], rotate)[0]
    eye = mesh[list(EYE_CONTOURS[0])]
    assert fm.signed_eye_opening(eye) == pytest.approx((28, 10 / 28))
    assert fm.signed_eye_opening(eye[(-np.arange(16)) % 16]) == pytest.approx((28, -10 / 28))
    assert fm.eye_opening(eye[(-np.arange(16)) % 16]) == fm.eye_opening(eye)
    np.testing.assert_array_equal(fm.visible_iris(mesh, 0, eye), mesh[468])
    assert fm.visible_iris(mesh[:468], 0, eye) is None
    eye[[4, 12]] = mesh[468]
    assert fm.visible_iris(mesh, 0, eye) is None
    eye[2] = np.nan
    assert fm.iris_inside_lids(mesh, 0, eye) is None


def test_iris_opacity_shortcut_matches_fully_covered_pixels_and_respects_partial_cover():
    from imageguard.evaluation.live_eye_texture import align_visible_irises

    frame, mesh, _ = _scene()
    mesh[468] = (80, 74)
    donor = mesh.copy()
    donor[468] = (82, 74)
    alpha = np.ones(frame.shape[:2], np.float32)
    grid = np.stack(np.indices(alpha.shape, dtype=np.float32)[::-1], axis=-1)

    def adjusted():
        uv = grid.copy()
        assert align_visible_irises(uv, alpha, mesh, donor, 0, 0, 80, frame.shape[:2]) == 1
        return uv

    covered = adjusted()
    alpha[78, 80] = 0.905
    np.testing.assert_array_equal(adjusted(), covered)
    alpha[77:81, 76:85] = 0.85
    assert grid[78, 80, 0] < adjusted()[78, 80, 0] < covered[78, 80, 0]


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


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("metric", [False, True])
def test_reopen_grid_restores_generated_aperture_after_a_wink(side, metric, monkeypatch):
    from dataclasses import replace

    camera, now, pts = _scene()
    ids = list(EYE_CONTOURS[side])
    prior, generated = now.copy(), now.copy()
    prior[ids, 1] = 74
    generated[ids, 1] = 74 + (now[ids, 1] - 74) * 0.70
    x = (80, 160)[side]
    crop = np.full_like(camera, 175)
    crop[71:78, x - 6:x + 7] = (26, 34, 78)
    # The crop still contains an iris, but the old fit samples through
    # it too quickly. This field has no folds for the legacy repair to find.
    y, _ = np.indices(camera.shape[:2], np.float32)
    offsets = np.zeros((*camera.shape[:2], 2), np.float32)
    offsets[..., 1] = np.clip((y - 74) * 0.65, -4, 4)
    comp = FaceTrackerCompositor(fade_seconds=0, full_face=True, coherent_3d_mode=metric)
    comp.eyewear = replace(comp.eyewear, rim_only=True)
    monkeypatch.setattr(comp, "_live_motion_maps", lambda *a, **kw: None)

    def render(reference, fresh=True):
        comp.update(
            crop, pts, face_crop=crop, crop_mat=np.eye(2, 3),
            crop_mask=np.ones(camera.shape[:2], np.float32), crop_fit_offsets=offsets,
            generated_mesh=generated, mesh_landmarks=reference,
        )
        result, state = comp.composite(camera, pts, mesh_landmarks=now, mesh_current=fresh)
        assert state == "pasted"
        return result

    baseline = render(now)
    recovered = render(prior)
    assert baseline[71, x, 1] > 130 and recovered[71, x, 1] < 75
    assert int(recovered[71, x, 2]) - int(recovered[71, x, 0]) > 30
    assert comp.last_decision["reopened_eyes"] == 1
    np.testing.assert_array_equal(recovered[45, x], baseline[45, x])
    other = np.s_[:, 120:] if side == 0 else np.s_[:, :120]
    np.testing.assert_array_equal(recovered[other], baseline[other])
    render(prior, fresh=False)
    assert not comp.last_decision.get("reopened_eyes")
    comp.reset()


@pytest.mark.parametrize("case", [
    "rim", "absent_iris", "unrelated_eye", "reversed", "bad_point", "outside", "bad_seam",
])
def test_reopen_grid_rejects_untrusted_apertures_and_seams(case):
    camera, mesh, _ = _scene()
    ids = list(EYE_CONTOURS[0])
    prior, generated = mesh.copy(), mesh.copy()
    prior[ids, 1] = 74
    generated[ids, 1] = 74 + (generated[ids, 1] - 74) * 0.70
    alpha = np.ones(camera.shape[:2], np.float32)
    uv = np.stack(np.indices(alpha.shape, dtype=np.float32)[::-1], axis=-1)
    if case == "rim":
        alpha[74, 80] = 0
    elif case == "absent_iris":
        generated[ids, 1] = 74
    elif case == "unrelated_eye":
        generated[ids, 0] += 30
    elif case == "reversed":
        generated[ids, 1] = 148 - generated[ids, 1]
    elif case == "bad_point":
        generated[ids[3], 0] = np.nan
    elif case == "outside":
        mesh[ids, 0] -= 70
    elif case == "bad_seam":
        uv[74, 56, 0] = 80
    before = uv.copy()
    assert align_reopening_eyes(uv, alpha, mesh, prior, generated, 0, 0, 80, alpha.shape) == 0
    np.testing.assert_array_equal(uv, before)


def test_reopen_grid_leaves_already_aligned_eye_and_gaze_untouched():
    camera, mesh, _ = _scene()
    ids = list(EYE_CONTOURS[0])
    prior = mesh.copy()
    prior[ids, 1] = 74
    alpha = np.ones(camera.shape[:2], np.float32)
    uv = np.stack(np.indices(alpha.shape, dtype=np.float32)[::-1], axis=-1)
    # This iris is looking sideways. Its height already matches the
    # target, so a blink must not recentre it.
    uv[..., 0] += 2
    before = uv.copy()
    assert align_reopening_eyes(uv, alpha, mesh, prior, mesh, 0, 0, 80, alpha.shape) == 0
    np.testing.assert_array_equal(uv, before)


@pytest.mark.parametrize("angle", [-24, 24])
def test_reopen_grid_follows_roll_and_preserves_cell_orientation(angle):
    camera, mesh, _ = _scene()
    ids = list(EYE_CONTOURS[0])
    prior, generated = mesh.copy(), mesh.copy()
    prior[ids, 1] = 74
    generated[ids, 1] = 74 + (generated[ids, 1] - 74) * 0.60
    matrix = cv2.getRotationMatrix2D((80, 74), angle, 1)
    current = cv2.transform(mesh[None], matrix)[0]
    alpha = np.ones(camera.shape[:2], np.float32)
    uv = np.stack(np.indices(alpha.shape, dtype=np.float32)[::-1], axis=-1)
    uv = cv2.transform(uv, cv2.invertAffineTransform(matrix))
    original = uv.copy()
    assert align_reopening_eyes(uv, alpha, current, prior, generated, 0, 0, 80, alpha.shape) == 1
    np.testing.assert_array_equal(uv[:, 110:], original[:, 110:])
    assert np.max(np.abs(uv - original)) > 1.0
    dx, dy = np.diff(uv, axis=1), np.diff(uv, axis=0)
    for a in (dx[1:], dx[:-1]):
        for b in (dy[:, 1:], dy[:, :-1]):
            assert np.all(a[..., 0] * b[..., 1] > a[..., 1] * b[..., 0])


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
