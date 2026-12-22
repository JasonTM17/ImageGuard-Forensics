"""Protect physical rims in the current camera image during fast compositing."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import IntEnum

import cv2
import numpy as np

from imageguard.evaluation.face_mesh import (
    BROW_CONTOURS,
    EYE_CONTOURS,
    FaceViewDirection,
)

# Eye centers at (52, 36) and (132, 36), horizontal separation 80 samples.
_SIZE = (184, 86)
_LENS_SIZE = (184, 104)
_BLACKHAT = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19))
_WIRE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_WIRE_PAD = np.ones((3, 3), np.uint8)
_WIRE_BANDS = ((4, 23), (154, 112))  # left edges of each outer wall and arc
_CLOSE = np.ones((5, 5), np.uint8)
_WALL_WIDTH = np.ones((1, 11), np.uint8)
_TEMPLE_PAD = (64, 44)
_TEMPLE_START = 10.0
_TEMPLE_RAMP = 3.0
_PROFILE_START = 9.0
_SIDE_BRIDGE_START = 12.0


def _temple_template() -> np.ndarray:
    """Feather the hinge and arm in the 80-sample eye coordinate system."""
    # Points run from the ear to the outer lens and back below the arm.
    outline = np.int32([[-55, -27], [12, 11], [34, 17], [32, 75], [13, 79], [-6, 57], [-48, 18]])
    mask = np.zeros((144, 116), np.float32)
    cv2.fillConvexPoly(mask, outline + np.int32(_TEMPLE_PAD), 1.0)
    return cv2.GaussianBlur(mask, (25, 25), 4, borderType=cv2.BORDER_CONSTANT)


_TEMPLE = _temple_template()


@dataclass(frozen=True, slots=True)
class EyewearConfig:
    """Keep both lens interiors and the wearer's eyes from the current capture."""

    keep_lenses: bool = True
    follow_bridge: bool = True
    recheck_lenses: bool = False
    compact_lenses: bool = True
    max_gap_s: float = 0.15
    # Camera-evidence lens recheck on stale frames may outlive exact frames
    # under Chrome/Meet load; bounded separately so exact-rim recovery stays tight.
    # Every stale frame still needs positive current-camera rim evidence and the
    # stored exact-confirmation eye reference (shift <=15% span).
    stale_recheck_gap_s: float = 1.20
    max_eye_shift_ratio: float = 0.15
    keep_temples: bool = True
    parallel_recheck: bool = False
    parallel_tracked: bool = False
    recover_motion: bool = True
    recover_profile: bool = True
    profile_window_s: float = 0.5
    turn_bridge: bool = True
    recover_eye_texture: bool = True
    # Preserve the physical frame while keeping the generated face visible
    # through transparent glass. Opaque occlusions still take precedence.
    rim_only: bool = False
    # Full-face overlays can paint an entire occluder when the mesh is late.
    recheck_obstruction: bool = False
    # False lets the generated face keep its own glasses/lens pixels (stronger
    # source identity on thick real frames); True overlays the camera lens/rim.
    protect_rims: bool = True


def _restore_crossing_rims(support: np.ndarray, ink: np.ndarray) -> None:
    """Recover a thin upper bar across an eye only on a confirmed pair of glasses."""
    # In the eye-aligned patch each aperture has radii (21, 9).
    # Require narrow strokes immediately outside BOTH sides. A lash or
    # pupil within the aperture alone must never reveal the camera eye.
    for cx in (52, 132):
        sides = support[21:49, cx - 26:cx + 27]
        if not sides[:, :5].any() or not sides[:, -5:].any():
            continue
        anchors = []
        for strip in (sides[:, :5], sides[:, -5:]):
            strong = strip > 0.5
            rows = np.flatnonzero(strong.sum(axis=1) >= 3)
            if not 2 <= len(rows) <= 8 or rows[-1] - rows[0] >= len(rows):
                break
            anchors.append((21 + float(rows.mean()), len(rows)))
        if len(anchors) != 2:
            continue
        (left, a), (right, b) = anchors
        if abs(left - right) > 9 or abs(a - b) > 3:
            continue
        # Fit a shallow arc between confirmed anchors outside the aperture.
        cols = np.arange(cx - 24, cx + 25)
        t = (cols - cx) / 24
        line = (left + right) * 0.5 + (right - left) * 0.5 * t
        arcs = line + np.arange(-4, 3)[:, None] * (1 - t * t)
        contrast = ink[np.rint(arcs).astype(np.intp), cols]
        evidence = np.minimum(contrast, 48).sum(axis=1)
        best = int(evidence.argmax())
        if np.count_nonzero(contrast[best] >= 20) < 44:
            continue
        # Centre a flat-topped stroke, avoiding a bias to its upper edge.
        center = arcs[evidence >= 0.97 * evidence[best]].mean(axis=0)
        roi = np.s_[23:50, cx - 24:cx + 25]
        distance = np.abs(np.arange(23, 50)[:, None] - center)
        radius = min(3.0, 0.25 * (a + b))
        weight = np.clip(radius + 0.5 - distance, 0, 1)
        # A wide lash can cover most of the arc while remaining detached
        # at both ends. Never fill gaps or include disconnected components.
        stroke = (ink[roi] > 15) & (weight > 0)
        _, labels = cv2.connectedComponents(stroke.astype(np.uint8))
        ends = np.where(support[roi][:, (0, -1)] > 0.5, labels[:, (0, -1)], 0)
        joined = (set(ends[:, 0]) & set(ends[:, 1])) - {0}
        if len(joined) != 1:
            continue
        actual = np.clip((ink[roi].astype(np.float32) - 10) / 26, 0, 1)
        np.maximum(support[roi], weight * actual * (labels == joined.pop()), out=support[roi])


def _rim_support(gray: np.ndarray, *, rim_only: bool = False) -> np.ndarray | None:
    """Require a bridge, both nose-side edges and both lower rims."""
    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, _BLACKHAT)
    bridge = cv2.blur(ink[13:43, 85:99], (9, 3))[:, 5:9]
    _, contrast, _, (_, peak) = cv2.minMaxLoc(bridge)
    if contrast < 38:
        return None
    y = 13 + peak
    for start in (67, 93):
        lane = ink[y + 4 : y + 23, start : start + 24]
        if np.count_nonzero(lane.max(axis=1) > 32) < 14:
            return None

    # Remove eyebrows and eyelids before the connectivity check. Closing is
    # only used to link short reflections. Never paint the filled gaps.
    cutoff = max(y - 14, 8)
    upper = ink[:cutoff].copy()
    ink[:cutoff] = 0
    # The lower rim descends with the bridge when glasses slide down the
    # nose. The compact legacy crop retains its original search limit.
    bottom = max(78, y + 51) if gray.shape[0] == _LENS_SIZE[1] else 78
    ink[bottom:] = 0
    ink[:, :6] = ink[:, -6:] = 0
    original = ink.copy() if rim_only else None
    for x in (52, 132):
        cv2.ellipse(ink, (x, 36), (21, 9), 0, 0, 360, 0, -1)
    connected = cv2.morphologyEx(cv2.compare(ink, 15, cv2.CMP_GT), cv2.MORPH_CLOSE, _CLOSE)
    _, labels = cv2.connectedComponents(connected)
    label = labels[y, 92]
    if not label:
        return None
    selected = labels == label
    for start in (24, 114):
        if selected[47 : bottom - 1, start : start + 46].any(axis=0).sum() < 20:
            return None
    # A high top bar can lie above the eyebrow exclusion. Restore only a
    # continuous arch joining both walls of an already confirmed lens.
    if selected[cutoff].any():
        ink[:cutoff] = upper
        for start in (6, 94):
            strip = np.s_[:cutoff + 1, start:start + 84]
            _, arcs = cv2.connectedComponents(cv2.compare(ink[strip], 15, cv2.CMP_GT))
            ends = np.where(selected[strip][-1], arcs[-1], 0)
            for label in set(ends[:28]) & set(ends[56:]) - {0}:
                selected[strip] |= arcs == label
    support = selected * np.clip((ink.astype(np.float32) - 10) / 26, 0, 1)
    if original is not None:
        _restore_crossing_rims(support, original)
    return support


def _blurred_rims(gray: np.ndarray) -> np.ndarray | None:
    """Locate four sidewalls when vertical motion has erased the lower rims."""
    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, _BLACKHAT)
    bridge = cv2.blur(ink[13:49, 85:99], (9, 3))[:, 5:9]
    _, contrast, _, (_, peak) = cv2.minMaxLoc(bridge)
    if contrast < 38:
        return None
    # On the normalized eye grid, allow a sloping edge to move five pixels
    # either way. Require support in at least 23 of the 31 sampled rows.
    centers = []
    for start, end, threshold in ((62, 92, 44), (92, 122, 44), (2, 32, 22), (152, 182, 22)):
        lane = ink[35:66, start:end]
        walls = cv2.dilate(cv2.compare(lane, threshold, cv2.CMP_GT), _WALL_WIDTH)
        hits = np.count_nonzero(walls, axis=0)
        count = hits.max()
        if count < 23:
            return None
        peaks = np.flatnonzero(hits == count)
        centers.append(start + int(peaks[len(peaks) // 2]))
    a, b, left, right = centers
    if not (12 <= b - a <= 40 and min(a - left, right - b) >= 44):
        return None
    support = np.zeros(gray.shape, np.float32)
    top = min(20, max(11, 13 + peak - 16))
    bottom = top + 58
    for x1, x2 in ((left, a), (b, right)):
        outline = np.int32([
            [x1 - 4, top], [x2 + 4, top], [x2 + 2, bottom - 7],
            [x2 - 6, bottom], [x1 + 6, bottom], [x1 - 2, bottom - 7],
        ])
        cv2.fillConvexPoly(support, outline, 1.0)
    cv2.rectangle(support, (a, top + 9), (b, top + 24), 1.0, -1)
    return support


def _lens_support(rim: np.ndarray, bridge_shift: int = 0, *, compact: bool = True) -> np.ndarray:
    """Fill each lens separately and feather outside the observed frame."""
    interior = np.zeros_like(rim, dtype=np.uint8)
    # A dark bridge and two connected lower rims have already been verified.
    # A reflection can interrupt part of a rim. Include the eye in its hull
    # even when the upper rim is washed out.
    for start, stop, center in ((6, 90, 52), (94, 178, 132)):
        ink = cv2.compare(rim[10:, start:stop], 0.22, cv2.CMP_GT)
        if compact:
            # All other points on a row are convex combinations of its
            # endpoints. Even disconnected reflections have the same hull.
            rows = np.flatnonzero(ink.any(axis=1)).astype(np.int32)
            if not rows.size:
                continue
            endpoints = np.empty((2, rows.size, 2), np.int32)
            endpoints[0, :, 0] = start + ink.argmax(axis=1)[rows]
            endpoints[1, :, 0] = stop - 1 - ink[:, ::-1].argmax(axis=1)[rows]
            endpoints[:, :, 1] = rows + 10
            points = endpoints.reshape(-1, 2)
        else:
            pixels = cv2.findNonZero(ink)
            if pixels is None:
                continue
            points = pixels.reshape(-1, 2) + np.int32([start, 10])
        eye = cv2.ellipse2Poly((center - bridge_shift, 36), (23, 12), 0, 0, 360, 15)
        cv2.fillConvexPoly(interior, cv2.convexHull(np.vstack((points, eye))), 255)
    # Feather outside the hull. Blurring the interior would reintroduce a
    # translucent second frame immediately inside the camera rim.
    distance = cv2.distanceTransform(255 - interior, cv2.DIST_L2, 3)
    fade = np.clip((distance - 1.0) / 6.0, 0.0, 1.0)
    support = np.maximum(rim, 1.0 - fade * fade * (3.0 - 2.0 * fade))
    if bridge_shift:
        # In profile, leaving a thin wedge of generated skin between the two
        # lenses can duplicate the nose edge. Close only horizontal gaps no
        # wider than twice the measured displacement, without extending down.
        kernel = np.ones((1, 2 * abs(bridge_shift) + 1), np.uint8)
        closed = cv2.morphologyEx(
            support, cv2.MORPH_CLOSE, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0,
        )
        np.maximum(support, closed, out=support)
    return support


def _bridge_offset(mesh: np.ndarray, matrix: np.ndarray, x0: int, y0: int) -> float:
    """Signed bridge displacement in the current eye-aligned patch."""
    nose = mesh[[168, 6]] - (x0, y0)
    bridge, lower = cv2.transform(nose[None], cv2.invertAffineTransform(matrix))[0]
    offset = bridge[0] - 92.0
    if not (
        abs(offset) <= 24 and 12 <= bridge[1] <= 48
        and abs(lower[0] - bridge[0]) <= 8 and 2 <= lower[1] - bridge[1] <= 24
    ):
        return 0.0
    return float(offset)


def _side_bridge(gray: np.ndarray, offset: float, *, rim_only: bool = False) -> tuple[np.ndarray | None, int]:
    """Retry the same bilateral rim check around a displaced nose bridge."""
    shift = round(float(offset))
    # Restore local contrast on the shadowed side for detection only. Keep
    # the original camera pixels for compositing and cap amplification at 2x.
    mean = cv2.blur(gray, (51, 51))
    normalized = cv2.divide(gray, np.maximum(mean, 64), scale=128)
    centered = cv2.warpAffine(
        normalized, np.float32([[1, 0, -shift], [0, 1, 0]]), _LENS_SIZE,
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE,
    )
    return _rim_support(centered, rim_only=rim_only), shift


def _temple_matrix(matrix: np.ndarray, offset: float) -> np.ndarray:
    """Anchor the near arm to the eyes, independent of any lens crop shift."""
    pad_x, pad_y = _TEMPLE_PAD
    result = matrix.copy()
    origin = -pad_x if offset > 0 else _LENS_SIZE[0] - 1 + pad_x
    result[:, 2] += matrix[:, :2] @ (origin, -pad_y)
    if offset < 0:
        result[:, 0] *= -1
    return result


def _obstructed_rim(patch: np.ndarray, gray: np.ndarray) -> np.ndarray | None:
    """Recover the outline when an opaque object covers one lower lens."""
    # A large flat area with different chroma under just one eye distinguishes
    # a solid obstruction from a wink, a lost reflection or a shadow.
    left, right = (cv2.meanStdDev(patch[51:87, x : x + 44]) for x in (28, 112))
    if min(left[1].max(), right[1].max()) > 15 or max(left[1].min(), right[1].min()) < 18:
        return None
    delta = left[0] - right[0]
    if np.ptp(delta) < 32:
        return None
    covered_left = left[1].max() < right[1].max()
    # Use the intact rim as a shape prior for the *mask* only. Never reflect
    # camera RGB. Require an outer sidewall as well as the nose and bottom.
    visible = gray if covered_left else cv2.flip(gray, 1)
    half = visible[:, 92:]
    rim = _rim_support(np.hstack((cv2.flip(half, 1), half)))
    if rim is None or np.count_nonzero(rim[30:64, 155:178].max(axis=1) > 0.4) < 16:
        return None
    return rim if covered_left else cv2.flip(rim, 1)


# Each projected opacity multiplier keeps its own origin and application
# order. Combining the lens and temple first changes float32 rounding.
@dataclass(frozen=True, slots=True)
class _RimLayer:
    x: int
    y: int
    multiplier: np.ndarray
    obstructed: bool = False


_RimLayers = tuple[_RimLayer, ...]


def _apply_layers(opacity: np.ndarray, layers: _RimLayers) -> bool:
    for layer in layers:
        x, y, multiplier = layer.x, layer.y, layer.multiplier
        h, w = multiplier.shape
        opacity[y : y + h, x : x + w] *= multiplier
    return bool(layers)


def _tracked_layers(
    camera: np.ndarray, mesh: np.ndarray, x0: int, y0: int,
    keep_lenses: bool, follow_bridge: bool, compact_lenses: bool, keep_temples: bool,
    turn_bridge: bool = True, *, cancel: threading.Event | None = None, rim_only: bool = False,
) -> _RimLayers:
    if mesh.shape not in ((468, 2), (478, 2)):
        return ()
    eyes = mesh[[33, 133, 362, 263]].reshape(2, 2, 2).mean(axis=1)
    return _eye_layers(
        camera, eyes, x0, y0, keep_lenses, mesh, follow_bridge, compact_lenses, keep_temples,
        turn_bridge=turn_bridge, cancel=cancel, rim_only=rim_only,
    )


def protect_dark_rims(
    camera: np.ndarray, opacity: np.ndarray, mesh: np.ndarray, x0: int, y0: int,
    *, keep_lenses: bool = False, follow_bridge: bool = True, compact_lenses: bool = True,
    keep_temples: bool = True, pending: Future[_RimLayers] | None = None,
) -> bool:
    return _apply_layers(opacity, current_rims(
        camera, mesh, x0, y0, keep_lenses=keep_lenses, follow_bridge=follow_bridge,
        compact_lenses=compact_lenses, keep_temples=keep_temples, pending=pending,
    ))


def current_rims(
    camera: np.ndarray, mesh: np.ndarray, x0: int, y0: int,
    *, keep_lenses: bool, follow_bridge: bool, compact_lenses: bool,
    keep_temples: bool, pending: Future[_RimLayers] | None, turn_bridge: bool = True,
    rim_only: bool = False,
) -> _RimLayers:
    """A late tracked check must fall back to checking this same camera image."""
    if pending is not None and pending.done() and not pending.cancelled() and pending.exception() is None:
        return pending.result()
    return _tracked_layers(
        camera, mesh, x0, y0, keep_lenses, follow_bridge, compact_lenses, keep_temples,
        turn_bridge, rim_only=rim_only,
    )


def _rim_plane(
    mesh: np.ndarray, x0: int, y0: int, view: FaceViewDirection | None,
) -> np.ndarray | None:
    """Map the 80-sample rim plane to this camera ROI under weak perspective."""
    if view is None or mesh.shape not in ((468, 2), (478, 2)) or not np.isfinite(mesh).all():
        return None
    vx, vy, vz = view
    if not (0.995 <= vx * vx + vy * vy + vz * vz <= 1.005 and vz >= 0.75):
        return None
    left, right = mesh[[33, 133, 362, 263]].reshape(2, 2, 2).mean(axis=1)
    dx, dy = (right - left) / 80.0
    if dx < 0.5 or abs(dy) > dx:
        return None
    # Image X follows projected face X. The ray uses Y up and Z towards
    # the camera. Divide by the foreshortened baseline squared to express
    # Y and Z displacements in units of the observed eye separation.
    q = 1.0 - vx * vx
    depth = 80.0 * 14.0 / 63.0  # nominal rim clearance / eye span in mm
    plane = np.float32([[1, vx * vy / q, -vx * vz * depth / q], [0, vz / q, vy * depth / q]])
    matrix = np.float32([[dx, -dy], [dy, dx]]) @ plane
    matrix[:, 2] += (left + right) * 0.5 - (x0, y0) - matrix[:, :2] @ (92, 36)
    return matrix


def _wire_stroke(band: np.ndarray, count: int) -> int:
    """Pick the most sustained stroke, counting each column only once.

    The wall bands are transposed. A thick, short glint on the cheek
    must not win over the thin arc even if it has more bright pixels.
    """
    rows, cols = np.nonzero(band)
    if len(cols) < 8:
        return 0
    width = band.shape[1]
    occupied = np.zeros((count, width), np.uint8)
    occupied[band[rows, cols], cols] = 1
    spans = cv2.reduce(occupied, 1, cv2.REDUCE_SUM, dtype=cv2.CV_32S)
    best = int(spans.argmax())
    return best if spans[best, 0] >= 8 else 0


def current_light_rims(
    camera: np.ndarray, mesh: np.ndarray, x0: int, y0: int, view: FaceViewDirection | None,
) -> _RimLayers:
    """Look for a reflective wire frame only after dark rims and occluders."""
    matrix = _rim_plane(mesh, x0, y0, view)
    if matrix is None:
        return ()
    patch = cv2.warpAffine(
        camera, matrix, _SIZE, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    shine = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, _WIRE)
    # A nose highlight is narrow. Require a horizontal bridge and paired
    # arcs. Compare with the noise floor below the eyes as well as the
    # two flanks of the bridge so grain cannot pass by chance.
    bridge = cv2.blur(shine[6:53, 79:105], (13, 3))[:, 10:16]
    _, peak, _, (x, y) = cv2.minMaxLoc(bridge[6:-6])
    if (
        peak < 11 or peak < 7 + (int(bridge[y, x]) + int(bridge[y + 12, x])) / 2
        or peak < 3 * cv2.mean(shine[50:81, 24:160])[0]
    ):
        return ()
    y += 12
    if np.count_nonzero(shine[y - 2:y + 3, 83:101].max(axis=0) > 9) < 13:
        return ()
    # A turn can hide one hinge. Require a strong upper arc on that
    # side, and keep the lower-arc requirement on both sides.
    missing_wall = False
    for wall, arc in _WIRE_BANDS:
        if np.count_nonzero(shine[16:49, wall:wall + 26].max(axis=1) > 16) < 7:
            if missing_wall or np.count_nonzero(shine[4:26, arc:arc + 49].max(axis=0) > 10) < 24:
                return ()
            missing_wall = True
        if np.count_nonzero(shine[51:80, arc:arc + 49].max(axis=0) > 10) < 12:
            return ()
    # Never fill an inferred outline. Keep only thin, locally supported
    # reflections outside the lens interiors and the projected nose.
    shine[:4] = shine[80:] = 0
    shine[y + 9:, 84:100] = 0
    for cx in (52, 132):
        cv2.ellipse(shine, (cx, 36), (22, 13), 0, 0, 360, 0, -1)
    shine[cv2.blur(shine, (5, 5)) < 5] = 0
    # A valid pair of glasses does not validate every bright pixel on the
    # cheeks. Keep strokes attached to the bridge, a wall or an arc. Never
    # close gaps in the mask, which would also attach small moving glints.
    count, labels = cv2.connectedComponents(cv2.compare(shine, 6, cv2.CMP_GT))
    center = _wire_stroke(labels[y - 2:y + 3, 83:101], count)
    if not center:
        return ()
    anchored = np.zeros(count, dtype=bool)
    anchored[center] = True
    for wall, arc in _WIRE_BANDS:
        anchored[_wire_stroke(labels[16:49, wall:wall + 26].T, count)] = True
        anchored[_wire_stroke(labels[4:26, arc:arc + 49], count)] = True
        anchored[_wire_stroke(labels[51:80, arc:arc + 49], count)] = True
    anchored[0] = False
    shine[~anchored[labels]] = 0
    support = np.clip((shine.astype(np.float32) - 6) / 18, 0, 1)
    support = cv2.GaussianBlur(cv2.dilate(support, _WIRE_PAD), (3, 3), 0.6)
    # The eye plane moves relative to the frame. Exclude actual lids and
    # brows after feathering so neither can pick up a second camera edge.
    inverse = cv2.invertAffineTransform(matrix)
    for indices in (*EYE_CONTOURS, *BROW_CONTOURS):
        points = np.take(mesh, indices, axis=0).astype(np.float32)
        points -= (x0, y0)
        polygon = np.rint(cv2.transform(points[None], inverse)[0]).astype(np.int32)
        cv2.fillPoly(support, [polygon], 0)
        # Protect the wider strip sampled by the brow stabilizer as well.
        cv2.polylines(support, [polygon], True, 0, 12 if indices in BROW_CONTOURS else 4)
    return _project_region(camera, support, matrix)


def recover_blurred_rims(
    camera: np.ndarray, opacity: np.ndarray, mesh: np.ndarray, x0: int, y0: int, config: EyewearConfig,
) -> bool:
    """Project only current camera evidence after a recent lens confirmation."""
    if mesh.shape not in ((468, 2), (478, 2)):
        return False
    eyes = mesh[[33, 133, 362, 263]].reshape(2, 2, 2).mean(axis=1)
    layers = _eye_layers(
        camera, eyes, x0, y0, True, mesh, False, config.compact_lenses, motion_only=True,
    )
    return _apply_layers(opacity, layers)


def profile_lens_plane(
    mesh: np.ndarray, x0: int, y0: int, *, min_offset: float = _PROFILE_START,
) -> tuple[np.ndarray, float] | None:
    """Measure bridge displacement along the eye axis, independent of camera roll."""
    if mesh.shape not in ((478, 2), (468, 2)):
        return None
    eyes = mesh[[33, 133, 362, 263]].reshape(2, 2, 2).mean(axis=1)
    dx, dy = (eyes[1] - eyes[0]) / 80
    if not np.isfinite([*eyes[0], dx, dy]).all() or dx < 0.5 or abs(dy) > dx:
        return None
    matrix = np.float32([[dx, -dy, 0], [dy, dx, 0]])
    matrix[:, 2] = eyes[0] - (x0, y0) - matrix[:, :2] @ (52, 36)
    nose, lower = cv2.transform(mesh[[168, 6]][None] - (x0, y0), cv2.invertAffineTransform(matrix))[0]
    offset = nose[0] - 92
    if not (
        min_offset <= abs(offset) <= 36 and 12 <= nose[1] <= 48
        and abs(lower[0] - nose[0]) <= 10 and 2 <= lower[1] - nose[1] <= 28
    ):
        return None
    return matrix, float(offset)


def recover_profile_rims(
    camera: np.ndarray, opacity: np.ndarray, mesh: np.ndarray, x0: int, y0: int,
    *, require_outer_wall: bool = False,
) -> bool:
    """On a turn, require the near arm, two walls and a lower lens edge."""
    plane = profile_lens_plane(mesh, x0, y0)
    if plane is None:
        return False
    matrix, offset = plane
    # Normalize both directions to the same near eye on the right. Add
    # 16 samples each side to include the arm outside the usual lens crop.
    temple = _temple_matrix(matrix, offset)
    if offset > 0:
        matrix[:, 2] += matrix[:, 0] * 183
        matrix[:, 0] *= -1
    matrix[:, 2] -= matrix[:, 0] * 16
    patch = cv2.warpAffine(
        camera, matrix, (216, 112), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    ink = cv2.morphologyEx(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), cv2.MORPH_BLACKHAT, _BLACKHAT)
    if (
        np.count_nonzero(ink[:37, 158:198].max(axis=0) > 38) < 35
        or np.count_nonzero(ink[32:68, 25:76].max(axis=1) > 25) < 21
        or np.count_nonzero(ink[32:68, 88:121].max(axis=1) > 25) < 21
        or np.count_nonzero(ink[64:100, 109:161].max(axis=0) > 18) < 36
    ):
        return False
    # Without a recent confirmation require a pronounced turn, a third
    # wall and a continuous high-contrast arm in the same normalized patch.
    if require_outer_wall and (
        abs(offset) < 14
        or np.count_nonzero(ink[37:74, 146:186].max(axis=1) > 25) < 28
        or np.count_nonzero(ink[:37, 158:198].max(axis=0) > 38) < 38
    ):
        return False
    # Eye separation foreshortens during yaw while the lens height stays
    # roughly constant in camera pixels. Leave a notch above the nose tip.
    bottom = 78 + round(0.9 * (abs(offset) - _PROFILE_START))
    outline = np.int32([
        [3, 15], [58, 7], [174, 7], [207, 12], [207, 43], [184, 48],
        [173, bottom - 4], [115, bottom], [101, 68], [86, 67], [77, bottom - 3], [18, bottom - 6],
    ])
    support = np.zeros(ink.shape, np.float32)
    cv2.fillPoly(support, [outline], 1)
    support = cv2.GaussianBlur(support, (21, 21), 3.5, borderType=cv2.BORDER_CONSTANT)
    layers = _project_region(camera, support, matrix)
    return bool(layers) and _apply_layers(opacity, layers + _project_region(camera, _TEMPLE, temple))


class LensMatch(IntEnum):
    """A recheck can protect the full lens even in rim-only mode."""

    NONE = 0
    CLEAR = 1
    OBSTRUCTED = 2


def recheck_lenses(
    camera: np.ndarray, opacity: np.ndarray, eyes: np.ndarray, x0: int, y0: int,
    previous: np.ndarray, config: EyewearConfig, *,
    cancel: threading.Event | None = None,
) -> LensMatch:
    """Use current image evidence only when both observed eyes stayed nearby."""
    if cancel is not None and cancel.is_set():
        return LensMatch.NONE
    span = float(np.linalg.norm(previous[1] - previous[0]))
    shift = float(np.linalg.norm(eyes - previous, axis=1).max())
    if not (span > 0 and shift <= config.max_eye_shift_ratio * span):
        return LensMatch.NONE
    layers = _eye_layers(
        camera, eyes, x0, y0, True, None, False, config.compact_lenses,
        cancel=cancel, rim_only=config.rim_only,
        recheck_obstruction=config.recheck_obstruction,
    )
    if not _apply_layers(opacity, layers):
        return LensMatch.NONE
    return LensMatch.OBSTRUCTED if layers[0].obstructed else LensMatch.CLEAR


_LensResult = tuple[np.ndarray, LensMatch] | None


def _lens_opacity(
    camera: np.ndarray, eyes: np.ndarray, x0: int, y0: int, previous: np.ndarray, config: EyewearConfig,
    cancel: threading.Event | None = None,
) -> _LensResult:
    opacity = np.ones(camera.shape[:2], np.float32)
    if match := recheck_lenses(camera, opacity, eyes, x0, y0, previous, config, cancel=cancel):
        return opacity, match
    return None


@dataclass(frozen=True, slots=True)
class LensCheck:
    """One capture only. The blend may have cropped the render ROI further."""

    job: Future[_LensResult]
    left: int
    top: int

    def apply_ready(self, opacity: np.ndarray, x: int, y: int) -> LensMatch:
        if not self.job.done() or self.job.cancelled() or self.job.exception() is not None:
            return LensMatch.NONE
        result = self.job.result()
        if result is None:
            return LensMatch.NONE
        support, match = result
        dx, dy = x - self.left, y - self.top
        h, w = opacity.shape
        if dx < 0 or dy < 0 or dx + w > support.shape[1] or dy + h > support.shape[0]:
            return LensMatch.NONE
        opacity *= support[dy : dy + h, dx : dx + w]
        return match


class LensWorker:
    """Single producer. Keep at most one job and never offer an old result."""

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-lenses")
        self._busy: Future[_LensResult] | Future[_RimLayers] | Future[np.ndarray | None] | None = None
        self._cancel: threading.Event | None = None

    def submit_if_idle(
        self, render: Callable[[], np.ndarray | None],
    ) -> Future[np.ndarray | None] | None:
        """Lend a free slot to the current render. Never queue behind a lens check."""
        if self._busy is not None and not self._busy.done():
            return None
        self._cancel = None
        job = self._pool.submit(render)
        self._busy = job
        return job

    def cancel_pending(self) -> None:
        """Ask a job the renderer already skipped to stop at its next stage."""
        if self._cancel is not None and self._busy is not None and not self._busy.done():
            self._cancel.set()

    def track(
        self, camera: np.ndarray, mesh: np.ndarray, x: int, y: int, config: EyewearConfig,
    ) -> Future[_RimLayers] | None:
        if self._busy is not None and not self._busy.done():
            return None
        cancel = threading.Event()
        job = self._pool.submit(
            _tracked_layers, camera.copy(), mesh.copy(), x, y,
            config.keep_lenses, config.follow_bridge, config.compact_lenses, config.keep_temples,
            config.turn_bridge, cancel=cancel, rim_only=config.rim_only,
        )
        self._busy = job
        self._cancel = cancel
        return job

    def start(
        self, camera: np.ndarray, eyes: np.ndarray, x: int, y: int,
        previous: np.ndarray, config: EyewearConfig,
    ) -> LensCheck | None:
        if self._busy is not None and not self._busy.done():
            return None
        cancel = threading.Event()
        # The capture buffer may be reused if the renderer finishes first.
        job = self._pool.submit(
            _lens_opacity, camera.copy(), eyes.copy(), x, y, previous.copy(), config, cancel,
        )
        self._busy = job
        self._cancel = cancel
        return LensCheck(self._busy, x, y)

    def close(self) -> None:
        if self._cancel is not None:
            self._cancel.set()
        self._pool.shutdown(wait=False, cancel_futures=True)


def _eye_layers(
    camera: np.ndarray, eyes: np.ndarray, x0: int, y0: int,
    keep_lenses: bool, mesh: np.ndarray | None, follow_bridge: bool, compact_lenses: bool,
    keep_temples: bool = False, *, motion_only: bool = False, turn_bridge: bool = True,
    cancel: threading.Event | None = None, rim_only: bool = False,
    recheck_obstruction: bool = False,
) -> _RimLayers:
    """Require a current mesh for profiles. A bounded recheck may detect an obstruction."""
    if cancel is not None and cancel.is_set():
        return ()
    left, right = eyes
    dx, dy = (right - left) / 80.0
    if not np.isfinite([*left, dx, dy]).all() or dx < 0.5 or abs(dy) > dx:
        return ()
    matrix = np.float32([[dx, -dy, 0], [dy, dx, 0]])
    matrix[:, 2] = left - (x0, y0) - matrix[:, :2] @ (52, 36)
    size = _LENS_SIZE if keep_lenses else _SIZE
    patch = cv2.warpAffine(
        camera, matrix, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    if cancel is not None and cancel.is_set():
        return ()
    if motion_only:
        rim = _blurred_rims(gray)
        if rim is None:
            return ()
        if cancel is not None and cancel.is_set():
            return ()
        return _project_region(camera, _lens_support(rim, compact=compact_lenses), matrix)
    support = _rim_support(gray, rim_only=keep_lenses and rim_only)
    if cancel is not None and cancel.is_set():
        return ()
    shift = 0
    offset = 0.0
    if keep_lenses and mesh is not None and follow_bridge:
        if support is None or keep_temples:
            offset = _bridge_offset(mesh, matrix, x0, y0)
        if support is None and abs(offset) >= _SIDE_BRIDGE_START:
            support, shift = _side_bridge(gray, offset, rim_only=rim_only)
    if cancel is not None and cancel.is_set():
        return ()
    obstructed = False
    # A stale-mesh recheck has already verified the eye displacement. If one
    # rim just disappeared, check for a new obstruction in either lens mode.
    if support is None and keep_lenses and (mesh is not None or rim_only or recheck_obstruction):
        support, shift = _obstructed_rim(patch, gray), 0
        if support is not None:
            obstructed = True
            offset = 0.0  # A mirrored single rim is not evidence of a visible arm.
        elif mesh is not None and turn_bridge and _PROFILE_START <= abs(offset) < _SIDE_BRIDGE_START:
            # Check both rims at the projected bridge before falling back to
            # camera-only eyes during a turn. Never override an occluded lens.
            support, shift = _side_bridge(gray, offset, rim_only=rim_only)
    if cancel is not None and cancel.is_set():
        return ()
    if support is None:
        return ()
    temple = None
    if keep_lenses:
        if not rim_only or obstructed:
            support = _lens_support(support, shift, compact=compact_lenses)
        else:
            # Cover the generated outline immediately beside the real rim.
            # Keep the aperture clear of this transition even on low glasses.
            # On a turn, the generated wall can drift into the lens. Increase
            # only the horizontal margin, keeping the eyelid cutouts below.
            extra = min(9, max(0, round(abs(offset) - 5)))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7 + 2 * extra, 7))
            band = cv2.dilate(support, kernel)
            band = cv2.GaussianBlur(band, (5, 5), 0.85)
            for cx in (52, 132):
                cv2.ellipse(band, (cx - shift, 36), (21, 9), 0, 0, 360, 0, -1)
            support = cv2.max(support, band)
        if cancel is not None and cancel.is_set():
            return ()
        if keep_temples and abs(offset) > _TEMPLE_START:
            temple = _temple_matrix(matrix, offset)
        if shift:
            matrix[:, 2] += matrix[:, 0] * shift
    layers = _project_region(camera, support, matrix, obstructed=obstructed)
    if not layers:
        return ()
    if temple is not None:
        # Project separately so rounding at the far rim is unchanged and the
        # extension can only reduce generated opacity, never reveal a second rim.
        strength = min(1.0, (abs(offset) - _TEMPLE_START) / _TEMPLE_RAMP)
        layers += _project_region(camera, _TEMPLE * strength, temple)
    return layers


def _project_region(
    camera: np.ndarray, support: np.ndarray, matrix: np.ndarray, *, obstructed: bool = False,
) -> _RimLayers:
    """Project a camera mask, consuming the local transform."""
    # Map just the eye band, even for a close-up with a large cheek/neck ROI.
    size = support.shape[::-1]
    corners = np.float32([[[0, 0], [size[0], 0], size, [0, size[1]]]])
    x, y, w, h = cv2.boundingRect(cv2.transform(corners, matrix))
    x1, y1 = min(x + w + 2, camera.shape[1]), min(y + h + 2, camera.shape[0])
    x, y = max(x - 2, 0), max(y - 2, 0)
    if x1 <= x or y1 <= y:
        return ()
    matrix[:, 2] -= (x, y)
    rim = cv2.warpAffine(support, matrix, (x1 - x, y1 - y))
    return (_RimLayer(x, y, 1.0 - rim, obstructed),)
