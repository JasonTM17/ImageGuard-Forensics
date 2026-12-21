"""Align brows and visible irises and recover eyelid detail through a blink."""

from __future__ import annotations

import math
from typing import NamedTuple

import cv2
import numpy as np

from imageguard.evaluation.face_mesh import (
    BROW_CONTOURS,
    EYE_CLOSED_RATIO,
    EYE_CONTOURS,
    eye_opening,
    iris_inside_lids,
    signed_eye_opening,
)

_BROW_ROWS = np.linspace(-0.085, 0.075, 23, dtype=np.float32)
_BROW_COLS = np.linspace(0.65, 3.35, 24, dtype=np.float32)


class _BrowState(NamedTuple):
    lift: float
    offset: float
    motion: float
    slant: float | None
    lid_slope: float


BrowHistory = dict[int, _BrowState]


def _brow_offset(
    grid: np.ndarray, alpha: np.ndarray, texture: np.ndarray,
    arch: np.ndarray, normal: np.ndarray, span: float,
) -> tuple[float, float | None] | None:
    """Measure overall displacement and opposing half-arch motion on one strip."""
    line = np.float32([np.interp(_BROW_COLS, np.arange(5), v) for v in arch.T]).T
    samples = line[None] + _BROW_ROWS[:, None, None] * span * normal
    # Even a fractional overhang mixes (0, 0) into the UV map. A dark
    # texture corner must never be counted as part of a clipped brow.
    if not (
        samples.min() >= 0 and samples[:, :, 0].max() <= grid.shape[1] - 1
        and samples[:, :, 1].max() <= grid.shape[0] - 1
    ):
        return None
    coverage = cv2.remap(alpha, samples, None, cv2.INTER_LINEAR)
    if not (coverage.mean() >= 0.80 and coverage[8:15].min() >= 0.35):
        return None
    uv = cv2.remap(grid, samples, None, cv2.INTER_LINEAR)
    if not np.isfinite(uv).all() or uv.min() < 0:
        return None
    if uv[:, :, 0].max() > texture.shape[1] - 1 or uv[:, :, 1].max() > texture.shape[0] - 1:
        return None
    strip = cv2.remap(texture, uv, None, cv2.INTER_LINEAR)
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    # Local skin level. Uniform skin or a shadow at the edge is not an anchor.
    k = int(0.85 * gray.size)
    skin = float(np.partition(gray.ravel(), k)[k])
    dark = np.maximum(skin - 12.0 - gray.astype(np.float32), 0)
    ink = dark.sum(axis=1)
    mass = float(ink.sum())
    if mass < 3 * gray.size:
        return None
    offset = float(ink @ _BROW_ROWS) / mass
    if abs(offset) >= 0.052:
        return None
    # The two ends can move in opposite directions with zero net offset.
    # Ignore the differential if one half is sparse or hidden in a shadow.
    left = dark[:, :dark.shape[1] // 2].sum(axis=1)
    left_mass = float(left.sum())
    right_mass = mass - left_mass
    slant = None
    if min(left_mass, right_mass) >= max(1.5 * gray.size, 0.22 * mass):
        left_offset = float(left @ _BROW_ROWS) / left_mass
        right_offset = (offset * mass - left_offset * left_mass) / right_mass
        if max(abs(left_offset), abs(right_offset)) < 0.052:
            slant = (right_offset - left_offset) * 0.5
    return offset, slant


def stabilize_brows(
    grid: np.ndarray, alpha: np.ndarray, texture: np.ndarray, mesh: np.ndarray,
    crop_to_frame: np.ndarray, origin: tuple[int, int], span: float,
    previous: BrowHistory, face_motion: float,
) -> BrowHistory:
    """Damp small generated brow slips before the final grid check and RGB lookup.

    Track lift, residual and pose displacement in units of eye separation.
    No pixel averaging. Missing evidence drops the history of that side.
    """
    history = {}
    if not math.isfinite(span) or span < 32:
        return history
    inverse = cv2.invertAffineTransform(crop_to_frame)[:, :2]
    local = np.float32(origin)
    for side, indices in enumerate(BROW_CONTOURS):
        brow = np.take(mesh, indices, axis=0) - local
        eye = np.take(mesh, EYE_CONTOURS[side], axis=0) - local
        # Lower and upper contours traverse the arch in opposite directions.
        arch = np.float32(0.5 * (brow[:5] + brow[:4:-1]))
        axis = arch[-1] - arch[0]
        width = float(np.linalg.norm(axis))
        if not 0.25 * span < width < 0.95 * span:
            continue
        axis /= width
        normal = np.float32([-axis[1], axis[0]])
        along = (arch - arch[0]) @ axis
        if np.any(np.diff(along) <= 0) or not np.isfinite(arch).all():
            continue
        height = (arch - arch[0]) @ normal
        lids = (eye - arch[0]) @ normal
        lift = float((lids[0] + lids[8]) * 0.5 - height.mean()) / span
        if not 0.09 < lift < 0.5 or not float(lids.min() - height.max()) > 0.075 * span:
            continue
        measured = _brow_offset(grid, alpha, texture, arch, normal, span)
        if measured is None:
            continue
        offset, slant = measured
        lid_slope = float(lids[8] - lids[0]) / span
        last = previous.get(side)
        if last is None:
            history[side] = _BrowState(lift, offset, face_motion, slant, lid_slope)
            continue
        delta = offset - last.offset
        # Release a raised brow or a new pose immediately. Limit distortion
        # even when a different feature briefly becomes the darkest stroke.
        # An outer end can rise without much change in mean lift. Use
        # the eye corners as a roll reference for both corrections.
        release = max(
            abs(delta) / 0.03, abs(lift - last.lift) / 0.045,
            abs(lid_slope - last.lid_slope) / 0.025,
        )
        # The same texture can serve several captures. Retain more of the
        # correction at rest. Require two small steps so one repeated pose
        # in the middle of a turn cannot re-engage the stronger damping.
        quiet = max(0.0, 1.0 - abs(lift - last.lift) / 0.015)
        quiet *= min(1.0, max(0.0, (0.025 - max(face_motion, last.motion)) / 0.020))
        gain = (0.85 + 0.11 * quiet) * min(1.0, max(0.0, 3.0 * (1 - release)))
        shift = max(-2.0, min(2.0, gain * delta * span))
        tilt = 0.0
        if slant is not None and last.slant is not None:
            drift = slant - last.slant
            change = abs(drift) / 0.022
            adjust = gain * 0.90 * min(1.0, max(0.0, 2.0 * (1.0 - change)))
            tilt = max(-1.2, min(1.2, adjust * drift * span))
            slant -= tilt / span
        history[side] = _BrowState(lift, offset - shift / span, face_motion, slant, lid_slope)
        if max(abs(shift), abs(tilt)) < 0.015:
            continue

        x, y, w, h = cv2.boundingRect(arch)
        pad = math.ceil(0.13 * span)
        x0, y0 = max(x - pad, 0), max(y - pad, 0)
        x1, y1 = min(x + w + pad, grid.shape[1]), min(y + h + pad, grid.shape[0])
        # Evaluate only the smooth weight on a small grid. The face itself
        # stays at native sampling resolution and never passes through resize.
        rw, rh = x1 - x0, y1 - y0
        if rw <= 0 or rh <= 0:
            continue
        nx, ny = min(rw, 48), min(rh, 24)
        xx = (np.arange(nx, dtype=np.float32) + 0.5) * (rw / nx) + (x0 - 0.5 - arch[0, 0])
        yy = (np.arange(ny, dtype=np.float32)[:, None] + 0.5) * (rh / ny) + (y0 - 0.5 - arch[0, 1])
        u = xx * axis[0] + yy * axis[1]
        v = xx * normal[0] + yy * normal[1]
        distance = np.abs(v - np.interp(u, along, height).astype(np.float32))
        weight = np.clip((0.113 - distance / span) / 0.065, 0, 1)
        weight *= np.clip(np.minimum(u, width - u) / (0.115 * span) + 0.42, 0, 1)
        weight *= np.clip((lids.min() - v - max(rw / nx, rh / ny)) / (0.04 * span), 0, 1)
        # Leave the central fifth to the common displacement. Centre it
        # on the tracked middle vertex even on a foreshortened arch.
        if abs(tilt) >= 0.015:
            relative = (u - along[2]) / width
            ramp = np.clip((np.abs(relative) - 0.10) / 0.10, 0, 1.2)
            weight *= np.clip(shift + tilt * np.copysign(ramp, relative), -2.0, 2.0)
        else:
            weight *= shift
        dx, dy = np.float32(inverse @ normal)
        patch = grid[y0:y1, x0:x1]
        move = cv2.resize(cv2.merge((weight * dx, weight * dy)), (rw, rh))
        cv2.add(patch, move, dst=patch)
    return history


def sync_closed_lids(
    face: np.ndarray, camera: np.ndarray, alpha: np.ndarray,
    mesh: np.ndarray, generated: np.ndarray | None, left: int, top: int, span: float,
    *, clear_lenses: bool, reference: np.ndarray | None = None,
) -> int:
    """Replace a residual open iris with current lid relief in generated skin colour."""
    count = 0
    for indices in EYE_CONTOURS:
        eye = np.take(mesh, indices, axis=0).astype(np.float32, copy=False)
        width, opening = eye_opening(eye)
        if not max(8.0, span * 0.16) <= width <= span * 0.70 or not np.isfinite(eye).all():
            continue
        if opening >= EYE_CLOSED_RATIO + 0.08:
            continue
        old_width, old_opening = 0.0, 0.0
        if generated is not None and len(generated) >= 468:
            old_width, old_opening = eye_opening(np.take(generated, indices, axis=0))
        valid_donor = old_width >= 6 and EYE_CLOSED_RATIO < old_opening <= 0.65
        if not clear_lenses and not valid_donor:
            continue
        # Check three central lid pairs. A single bad landmark should not
        # close the other eye, or turn an open iris into a skin patch.
        axis = (eye[8] - eye[0]) / width
        normal = np.float32([-axis[1], axis[0]])
        middle = (eye[0] + eye[8]) * 0.5
        pairs = eye[[3, 4, 5, 13, 12, 11]] - middle
        if np.max(np.abs(pairs @ axis)) > 0.36 * width or np.max(np.abs(pairs @ normal)) > 0.30 * width:
            continue
        heights = np.abs((pairs[:3] - pairs[3:]) @ normal) / width
        opening = max(opening, float(np.median(heights)))
        # With a 22 px eye, a three-pixel landmark gap can still describe
        # a closed lash. Fade out at the same opening, but remove the old
        # pupil sooner as resolution falls. Keep each eye independent.
        small = min(1.0, max(0.0, (36.0 - width) / 12.0))
        fade = 0.08 - 0.04 * small
        strength = float(np.clip((EYE_CLOSED_RATIO + 0.08 - opening) / fade, 0.0, 1.0))
        # A sustained squint can also span just three pixels. Keep the
        # generated eye when the capture and current apertures agree.
        # Fade this out on a real closure or a wide, stale donor iris.
        if (
            valid_donor and EYE_CLOSED_RATIO < opening < EYE_CLOSED_RATIO + 0.08
            and reference is not None and reference.shape in ((468, 2), (478, 2))
        ):
            prior = np.take(reference, indices, axis=0)
            prior_width, before = eye_opening(prior)
            if prior_width >= 6 and before > EYE_CLOSED_RATIO and np.isfinite(prior).all():
                stable = max(0.0, 1.0 - abs(opening - before) / 0.04)
                visible = min(1.0, (min(opening, before) - EYE_CLOSED_RATIO) / 0.025)
                margin = min(old_opening - EYE_CLOSED_RATIO, 0.24 - old_opening)
                strength *= 1.0 - stable * visible * min(1.0, max(0.0, margin / 0.05))
        if strength == 0:
            continue
        strength = strength * strength * (3.0 - 2.0 * strength)
        # Follow roll and cover the *old* aperture, not just the thin
        # closed contour. Work only in a small rectangle around this eye.
        cx, cy = middle - (left, top)
        # A few pixels of alignment error can leave the old lower lash
        # below the lid in a small face. Taper the extra support as the
        # eye grows, without changing the closed/open decision.
        radius = (0.85 + 0.12 * small) * width
        x0, x1 = max(0, int(cx - radius)), min(face.shape[1], int(cx + radius) + 1)
        y0, y1 = max(0, int(cy - radius)), min(face.shape[0], int(cy + radius) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        dx = np.arange(x0, x1, dtype=np.float32) - np.float32(cx)
        dy = np.arange(y0, y1, dtype=np.float32)[:, None] - np.float32(cy)
        u = (dx * axis[0] + dy * axis[1]) / ((0.70 + 0.10 * small) * width)
        vertical = 0.40 + 0.24 * small
        v = (dx * normal[0] + dy * normal[1]) / (vertical * width)
        # An open donor can leave a second dark lash below the current
        # lid. Extend towards the cheek only, in the rolled eye's basis.
        if valid_donor and old_opening > 0.20 and small < 1.0:
            lower = min(0.64, 0.40 + 2.0 * (old_opening - 0.20))
            if lower > vertical:
                v = np.where(v > 0, v * (vertical / lower), v)
        r2 = u * u + v * v
        area = np.s_[y0:y1, x0:x1]
        visible = alpha[area] > 0.65
        surround = (r2 >= 0.90) & (r2 <= 1.40) & visible
        if np.count_nonzero(surround) < 12 or not np.any(visible & (r2 < 0.45)):
            continue
        dst = face[area]
        luma = cv2.cvtColor(camera[area], cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Match the surrounding tone without copying camera RGB, changing
        # alpha, or using the dark pupil to estimate the colour of the lid.
        tone = np.median(dst[surround].astype(np.float32) - luma[surround, None], axis=0)
        if small:
            # Retain the narrow dark lash, without bright halos around it.
            local = cv2.GaussianBlur(luma, (0, 0), max(0.85, 0.10 * width))
            luma += small * np.clip(0.85 * (luma - local), -20.0, 0.0)
        # Tone and lash detail use the full halo. Only the nonzero ellipse
        # contributes colour to the eye.
        x, y, w, h = cv2.boundingRect(cv2.compare(r2, 1.0, cv2.CMP_LT))
        support = np.s_[y:y + h, x:x + w]
        dst = dst[support]
        gray = luma[support]
        lid = cv2.merge((gray, gray, gray))
        cv2.add(lid, tuple(map(float, tone)), dst=lid)
        np.clip(lid, 0, 255, out=lid)
        amount = np.clip((1.0 - r2[support]) / 0.45, 0.0, 1.0) * strength
        amount *= np.clip((alpha[area][support] - 0.35) / 0.30, 0.0, 1.0)
        # Keep the sum in float32 before rounding. Adding directly to a
        # byte buffer changes half-level ties along the eyelid.
        cv2.subtract(lid, dst, dst=lid, dtype=cv2.CV_32F)
        cv2.multiply(lid, cv2.merge((amount, amount, amount)), dst=lid)
        cv2.add(lid, dst, dst=lid, dtype=cv2.CV_32F)
        dst[:] = np.rint(lid, out=lid)
        count += 1
    return count


def _collapsed(uv: np.ndarray, contour: np.ndarray, source_width: float) -> bool:
    """Require both a fold or singularity and less than one row of donor detail."""
    rows, cols = uv.shape[:2]
    x, y, w, h = cv2.boundingRect(contour)
    if x < 1 or y < 1 or x + w >= cols or y + h >= rows:
        return False
    field = uv[y - 1:y + h + 1, x - 1:x + w + 1]
    # Absolute areas prevent cancellation where a folded map runs backwards
    # over an otherwise usable texture. Include one-sided differences for
    # vertices that round up into the last row or column of the halo.
    dx, dy = np.gradient(field, axis=(1, 0))
    jacobian = dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]
    if not np.any(jacobian <= 0):
        return False  # A thin but ordered mapping may be a genuine partial blink.
    # Rasterize with the same one-pixel halo. Clipping subpixel vertices at
    # the bounding box before filling can change the support at the boundary.
    interior = np.zeros((h + 2, w + 2), np.uint8)
    polygon = np.rint((contour - (x - 1, y - 1)) * 16).astype(np.int32)
    cv2.fillPoly(interior, [polygon], 1, shift=4)
    signed = jacobian[interior > 0]
    return bool(np.any(signed <= 0) and np.abs(signed).sum() < source_width)


def _basis(points: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Corner-aligned basis, signed midline and height in eye-width units."""
    x, y = points[8] - points[0]
    axes = np.float32([[x, y], [-y, x]])
    heights = (points[[4, 12]] - points[0]) @ (axes[1] / (x * x + y * y))
    return axes, float(heights.mean()), float(heights[0] - heights[1])


def _positive_cells(uv: np.ndarray) -> bool:
    """Check all four corners of each bilinear cell, including the feather."""
    ux, vx = cv2.split(cv2.subtract(uv[:, 1:], uv[:, :-1]))
    uy, vy = cv2.split(cv2.subtract(uv[1:], uv[:-1]))
    return all(
        cv2.subtract(cv2.multiply(ux[r], vy[:, c]), cv2.multiply(vx[r], uy[:, c])).min() > 0
        for r in (slice(None, -1), slice(1, None)) for c in (slice(None, -1), slice(1, None))
    )


def align_reopening_eyes(
    uv: np.ndarray, alpha: np.ndarray, mesh: np.ndarray, reference: np.ndarray,
    generated: np.ndarray, left: int, top: int, span: float, crop_shape: tuple[int, int],
) -> int:
    """Fit still-visible donor irises to lids reopening since the crop was captured.

    The original closed observation can compress even a nonfolding fit.
    Correct only the coordinates before the RGB lookup. Never fabricate an
    iris from a closed donor or bring in pixels from another frame.
    """
    count = 0
    for indices in EYE_CONTOURS:
        prior = np.take(reference, indices, axis=0)
        ref_width, ref_open = eye_opening(prior)
        if ref_width < 6 or not 0 <= ref_open < 0.17:
            continue
        eye = np.take(mesh, indices, axis=0).astype(np.float32, copy=False) - np.float32((left, top))
        donor = np.take(generated, indices, axis=0)
        width, opening = eye_opening(eye)
        gen_width, gen_open = eye_opening(donor)
        if (
            not max(10.0, span * 0.16) <= width <= span * 0.70
            or not 0.15 < opening < 0.56 or opening <= ref_open
            or gen_width < 7 or not EYE_CLOSED_RATIO < gen_open < 0.58
            or not np.isfinite(eye).all() or not np.isfinite(donor).all()
        ):
            continue
        axes, mid, height = _basis(eye)
        gen_axes, gen_mid, gen_height = _basis(donor)
        if min(height, gen_height) <= 0 or max(abs(mid), abs(gen_mid)) > 0.24:
            continue
        cx, cy = (eye[0] + eye[8]) * 0.5
        # Include an unchanged ring so that the seam is checked as well.
        radius = int(width * 0.81) + 3
        x0, y0 = int(cx) - radius, int(cy) - radius
        x1, y1 = int(cx) + radius + 1, int(cy) + radius + 1
        if x0 < 0 or y0 < 0 or x1 > uv.shape[1] or y1 > uv.shape[0]:
            continue
        if not alpha[int(cy), int(cx)] > 0.65:
            continue
        region = uv[y0:y1, x0:x1]
        # Do not pull in another feature when the estimated eye centres
        # disagree, even if both contours have a plausible opening.
        center_error = region[radius, radius] - (donor[0] + donor[8]) * 0.5
        if not float(center_error @ center_error) <= (0.35 * gen_width) ** 2:
            continue
        # A previous blink by itself does not imply a bad fit. Only
        # resample if the grid crosses more rows than the donor aperture,
        # otherwise preserve the existing alignment and gaze.
        lids = cv2.remap(uv, eye[[4, 12]][:, None], None, cv2.INTER_LINEAR)[:, 0]
        sampled = float((lids[0] - lids[1]) @ gen_axes[1]) / (gen_width * gen_width)
        if not sampled > gen_height + 0.015:
            continue
        dx = np.arange(x0, x1, dtype=np.float32) - cx
        dy = np.arange(y0, y1, dtype=np.float32)[:, None] - cy
        u = (dx * axes[0, 0] + dy * axes[0, 1]) / (width * width)
        v = (dx * axes[1, 0] + dy * axes[1, 1]) / (width * width)
        feather = np.clip((1.0 - (u / 0.76) ** 2 - (v / 0.60) ** 2) / 0.65, 0.0, 1.0)
        scale = min(1.2, max(0.5, gen_height / height))
        normal = v + np.clip(gen_mid - mid + (v - mid) * (scale - 1.0), -0.17, 0.17)
        to_donor = np.column_stack((gen_axes.T, donor[0]))
        target = cv2.transform(cv2.merge((u + 0.5, normal)), to_donor)
        tx, ty = cv2.split(target)
        if tx.min() < 1 or ty.min() < 1 or tx.max() >= crop_shape[1] - 2 or ty.max() >= crop_shape[0] - 2:
            continue
        strength = min(1.0, (opening - 0.15) / 0.08, (0.17 - ref_open) / 0.07)
        delta = cv2.multiply(cv2.subtract(target, region), cv2.merge((feather, feather)))
        for fraction in (1.0, 0.65, 0.35):
            candidate = cv2.addWeighted(region, 1.0, delta, strength * fraction, 0.0)
            if _positive_cells(candidate):
                region[:] = candidate
                count += 1
                break
    return count


def align_visible_irises(
    uv: np.ndarray, alpha: np.ndarray, mesh: np.ndarray, generated: np.ndarray,
    left: int, top: int, span: float, crop_shape: tuple[int, int],
) -> int:
    """Move the visible iris as a disk in the existing inverse map, before RGB lookup."""
    # Only dense observations carry iris centres. Apply once per new
    # mapping so the correction never accumulates across camera frames.
    if mesh.shape != (478, 2) or generated.shape != (478, 2):
        return 0
    count = 0
    for side, indices in enumerate(EYE_CONTOURS):
        eye = np.take(mesh, indices, axis=0)
        donor = np.take(generated, indices, axis=0)
        width, opening = signed_eye_opening(eye)
        gen_width, gen_open = signed_eye_opening(donor)
        if (
            not max(13.0, span * 0.16) <= width <= span * 0.70 or gen_width < 9
            or not 0.18 < opening < 0.55 or not 0.16 < gen_open < 0.55
        ):
            continue
        center = iris_inside_lids(mesh, side, eye)
        source = iris_inside_lids(generated, side, donor)
        if center is None or source is None:
            continue
        local = center.astype(np.float32, copy=False) - np.float32((left, top))
        x, y = map(round, local)
        radius = math.ceil(0.46 * width) + 1
        if x < radius or y < radius or x + radius >= uv.shape[1] or y + radius >= uv.shape[0]:
            continue
        if not alpha[y, x] > 0.9:
            continue
        # Measure the residual after pose, expression and lid fitting.
        # A dead zone damps tiny errors. Taper out before the match is
        # too far away to be trusted, and never shift more than 7.5%.
        sample = cv2.remap(uv, local.reshape(1, 1, 2), None, cv2.INTER_LINEAR)[0, 0]
        correction = source - sample
        ratio = float(np.linalg.norm(correction)) / gen_width
        if not 0.012 < ratio < 0.16:
            continue
        gain = min(0.90, (ratio - 0.012) / 0.025, 0.075 / ratio, (0.16 - ratio) / 0.05)
        gain *= min(1.0, (opening - 0.18) / 0.04, (gen_open - 0.16) / 0.04)
        r = np.arange(-radius, radius + 1, dtype=np.float32)
        dx, dy = r + (x - local[0]), r + (y - local[1])
        # Translate the pupil with constant slope at its core. Keep an
        # unchanged border so the Jacobian check includes the whole seam.
        distance = cv2.sqrt(dx * dx + (dy * dy)[:, None]) / width
        blend = ((0.46 - distance) / 0.33).clip(0, 1)
        blend *= blend * (3.0 - 2.0 * blend)
        area = np.s_[y - radius:y + radius + 1, x - radius:x + radius + 1]
        region = uv[area]
        support = alpha[area]
        # A fully covered iris needs no per-pixel opacity adjustment.
        if not support.min() >= 0.91:
            blend *= ((support - 0.70) / 0.20).clip(0, 1)
        u, v = cv2.split(region)
        u = cv2.addWeighted(u, 1, blend, float(gain * correction[0]), 0)
        v = cv2.addWeighted(v, 1, blend, float(gain * correction[1]), 0)
        if u.min() < 1 or v.min() < 1 or u.max() >= crop_shape[1] - 2 or v.max() >= crop_shape[0] - 2:
            continue
        candidate = cv2.merge((u, v))
        if _positive_cells(candidate):
            region[:] = candidate
            count += 1
    return count


def recover_eye_texture(
    face: np.ndarray,
    source: np.ndarray,
    uv: np.ndarray,
    eye: np.ndarray,
    donor: np.ndarray,
    transmission: np.ndarray,
    protected: np.ndarray,
    feather: int,
) -> bool:
    """Replace only the donor contribution newly exposed inside the current lens."""
    width, opening = eye_opening(eye)
    gen_width, gen_opening = eye_opening(donor)
    if min(opening, gen_opening) <= EYE_CLOSED_RATIO or min(width, gen_width) < 6:
        return False
    if not _collapsed(uv, eye, gen_width):
        return False
    axes, mid, height = _basis(eye)
    gen_axes, gen_mid, gen_height = _basis(donor)
    if height * gen_height <= 0:
        return False
    x, y, w, h = cv2.boundingRect(eye)
    pad = feather + 2
    left, top = max(x - pad, 0), max(y - pad, 0)
    region = np.s_[top:y + h + pad, left:x + w + pad]
    dst = face[region]
    before = transmission[region]
    after = cv2.subtract(1.0, protected[region])
    fraction = np.divide(after - before, after, out=np.zeros_like(after), where=after > 0)
    np.clip(fraction, 0.0, 1.0, out=fraction)
    if not fraction.any():
        return False
    xy = np.stack(np.indices(dst.shape[:2], dtype=np.float32)[::-1], axis=-1)
    xy += np.float32([left, top])
    local = (xy - eye[0]) @ (axes.T / np.float32(width * width))
    # Preserve the corners and match the height at the central lid pair.
    # Vertical slope stays positive since both contours have the same winding.
    weight = np.sin(np.pi * np.clip(local[..., 0], 0.0, 1.0)) ** 2
    v = local[..., 1]
    v += weight * (gen_mid + (v - mid) * (gen_height / height) - v)
    coords = local @ gen_axes + donor[0]
    if (
        not np.isfinite(coords).all() or np.any(coords < 0)
        or np.any(coords >= np.float32(source.shape[1::-1]) - 1)
    ):
        return False
    sampled = cv2.remap(source, coords, None, cv2.INTER_CUBIC)
    dst[:] = np.clip(
        np.rint(dst + (sampled.astype(np.float32) - dst) * fraction[..., None]), 0, 255
    ).astype(np.uint8)
    return True
