"""Recover detail when a blink collapses the inverse warp behind glasses."""

from __future__ import annotations

import cv2
import numpy as np

from imageguard.evaluation.face_mesh import EYE_CLOSED_RATIO, eye_opening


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
