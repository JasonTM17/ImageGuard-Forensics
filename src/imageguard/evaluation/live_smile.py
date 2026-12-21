"""Map generated lip texture and control highlights inside the mouth."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from imageguard.evaluation.face_mesh import (
    INNER_LIP_CONTOUR,
    OUTER_LIP_CONTOUR,
    lip_opening,
)
from imageguard.evaluation.face_surface import _SIZE, _raster

_LIPS = OUTER_LIP_CONTOUR + INNER_LIP_CONTOUR
_I = np.arange(len(OUTER_LIP_CONTOUR))
_J = np.roll(_I, -1)
_N = len(_I)
# Each inner lip point corresponds to the outer point with the same index.
_STRIP = np.vstack((np.stack((_I, _J, _I + _N), 1), np.stack((_J, _J + _N, _I + _N), 1)))


def enamel_weight(bgr: np.ndarray) -> np.ndarray:
    """Soft support for light, low-chroma pixels inside an open mouth."""
    b, g, r = cv2.split(bgr)
    lo = cv2.min(cv2.min(b, g), r)
    hi = cv2.max(cv2.max(b, g), r)
    neutral = np.clip((46.0 - (hi - lo).astype(np.float32)) / 24.0, 0.0, 1.0)
    return neutral * np.clip((lo.astype(np.float32) - 76.0) / 42.0, 0.0, 1.0)


@dataclass(slots=True)
class SmilePatch:
    x: int
    y: int
    color: np.ndarray
    opacity: np.ndarray

    def apply(self, face: np.ndarray, mask: np.ndarray, left: int, top: int) -> bool:
        x, y = self.x - left, self.y - top
        h, w = self.opacity.shape
        if x < 0 or y < 0 or x + w > mask.shape[1] or y + h > mask.shape[0]:
            return False
        area = np.s_[y:y + h, x:x + w]
        # Replace a share of the layer without accumulating opacity under occlusions.
        old = np.maximum(mask[area] - self.opacity, 0.0)
        cv2.blendLinear(face[area], self.color, old, self.opacity, dst=face[area])
        mask[area] = old + self.opacity
        return True


def model_smile(
    mesh: np.ndarray, generated: np.ndarray, crop: np.ndarray,
    mask: np.ndarray, left: int, top: int, eye_span: float,
) -> SmilePatch | None:
    if mesh.shape not in ((468, 2), (478, 2)) or eye_span < 12:
        return None
    points = np.take(mesh, _LIPS, axis=0).astype(np.float32)
    inner = points[_N:]
    width, opening = lip_opening(inner)
    if not max(14, 0.75 * eye_span) < width <= 1.3 * eye_span or not 0.10 < opening < 0.6:
        return None
    dx, dy = inner[10] - inner[0]
    center = (inner[5] + inner[15] - inner[0] - inner[10]) * 0.5
    lift = float(center @ (-dy, dx)) / width**2
    # A dropped jaw alone moves the midpoint down. Require both corners
    # to reach the upper lip line (within one twentieth of the smile width).
    upper_lift = lift - 0.5 * opening
    if lift <= 0.065 or upper_lift <= -0.05 or not np.isfinite(points).all():
        return None
    source = np.take(generated, _LIPS, axis=0).astype(np.float32)
    sw, so = lip_opening(source[_N:])
    if sw < 12 or not 0.07 < so < 0.65 or abs(so - opening) >= 0.25:
        return None
    if np.any(source < 0) or np.any(source >= np.array(crop.shape[1::-1]) - 1):
        return None
    x, y, w, h = cv2.boundingRect(points)
    u, v = x - left, y - top
    if (min(u, v) < 0 or u + w > mask.shape[1] or v + h > mask.shape[0]
            or not width <= w <= 1.65 * width or not 4 <= h <= width):
        return None
    # Reuse the mesh rasterizer on a small fixed grid. The open cavity has
    # no triangles. Sample slightly inside each lip to avoid resampling teeth.
    grid = np.zeros((len(points), 3), np.float32)
    grid[:, :2] = (points - (x, y) + 0.5) * (_SIZE / w, _SIZE / h) - 0.5
    pixel, face, weight, _ = _raster(grid[_STRIP])
    if not len(pixel):
        return None
    source[_N:] += (source[:_N] - source[_N:]) * 0.18
    coords = np.einsum("ij,ijk->ik", weight, source[_STRIP[face]])
    colors = cv2.remap(crop, coords[:, None], None, cv2.INTER_LINEAR)[:, 0]
    layer = np.zeros((_SIZE, _SIZE, 4), np.float32)
    layer.reshape(-1, 4)[pixel, :3] = colors
    layer.reshape(-1, 4)[pixel, 3] = 1
    soft = cv2.resize(cv2.GaussianBlur(layer, (5, 5), 1), (w, h))
    coverage = soft[:, :, 3].copy()
    color = np.rint(soft[:, :, :3] / np.maximum(coverage[:, :, None], 1e-5)).astype(np.uint8)
    cv2.fillPoly(coverage, [np.rint(inner - (x, y)).astype(np.int32)], 0)
    strength = min(1.0, (opening - 0.10) / 0.06, (lift - 0.065) / 0.035,
                   (width / eye_span - 0.75) / 0.10, (0.25 - abs(so - opening)) / 0.15,
                   (upper_lift + 0.05) / 0.025)
    return SmilePatch(x, y, color, coverage * mask[v:v + h, u:u + w] * strength)
