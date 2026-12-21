"""Track visible parts of a textured MediaPipe surface between camera frames."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, lru_cache

import cv2
import numpy as np

_SIZE = 80
_PIXEL_XY = np.indices((_SIZE, _SIZE), dtype=np.float32)[::-1].reshape(2, -1).T.copy()
_PIXEL_XY.flags.writeable = False


@cache
def _triangles() -> np.ndarray | None:
    try:
        from mediapipe.tasks.python.vision.face_landmarker import (
            FaceLandmarksConnections,
        )

        connections = FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
    except (AttributeError, ImportError):
        return None
    return np.array([edge.start for edge in connections], dtype=np.intp).reshape(-1, 3)


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


@lru_cache(maxsize=1)
def _surface_neighbors(topology: bytes) -> np.ndarray:
    """Same face or shared edge in the fixed landmark mesh, independent of pose."""
    triangles = np.frombuffer(topology, dtype=np.intp).reshape(-1, 3)
    # One extra column handles owner -1 (no surface) without ever treating
    # the final triangle as visible. Vertex-only contact is not an edge.
    table = np.zeros((len(triangles), len(triangles) + 1), dtype=bool)
    np.fill_diagonal(table, True)
    incident: dict[tuple[int, int], list[int]] = {}
    for face, (a, b, c) in enumerate(np.sort(triangles, axis=1).tolist()):
        for edge in ((a, b), (a, c), (b, c)):
            previous = incident.setdefault(edge, [])
            for other in previous:
                table[face, other] = table[other, face] = True
            previous.append(face)
    table.flags.writeable = False
    return table


def _raster(
    triangles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xy = triangles[:, :, :2]
    tip = xy[:, 0]
    u_edge, v_edge = xy[:, 1] - tip, xy[:, 2] - tip
    area = _cross(u_edge, v_edge)
    lo = np.minimum(np.minimum(tip, xy[:, 1]), xy[:, 2])
    hi = np.maximum(np.maximum(tip, xy[:, 1]), xy[:, 2])
    left = np.clip(np.ceil(lo), 0, _SIZE).astype(np.intp)
    right = np.clip(np.floor(hi), -1, _SIZE - 1).astype(np.intp)
    size = np.maximum(right - left + 1, 0)
    counts = size[:, 0] * size[:, 1]
    # Front-facing triangles have negative signed area in the image's Y-down coordinates.
    counts[area >= -1e-4] = 0
    if counts.sum() > _SIZE**2 * 12:
        counts.fill(0)

    face = np.repeat(np.arange(len(triangles)), counts)
    offset = np.arange(len(face)) - (np.cumsum(counts) - counts)[face]
    # Only nonempty boxes occur in face. Gather one coordinate at a
    # time to avoid materializing a pair of edge vectors per pixel.
    row, col = np.divmod(offset, size[:, 0][face])
    col += left[:, 0][face]
    row += left[:, 1][face]
    dx = col.astype(np.float32) - tip[:, 0][face]
    dy = row.astype(np.float32) - tip[:, 1][face]
    denominator = area[face]
    u = (dx * v_edge[:, 1][face] - dy * v_edge[:, 0][face]) / denominator
    v = (u_edge[:, 0][face] * dy - u_edge[:, 1][face] * dx) / denominator
    inside = np.flatnonzero((u >= -1e-5) & (v >= -1e-5) & (u + v <= 1.00001))
    face = face[inside]
    pixel = row[inside] * _SIZE + col[inside]
    u, v = u[inside], v[inside]
    weights = np.column_stack((1.0 - u - v, u, v))
    depth = np.einsum("ij,ij->i", np.take(triangles[:, :, 2], face, axis=0), weights)
    nearest = np.full(_SIZE**2, np.inf, dtype=np.float32)
    np.minimum.at(nearest, pixel, depth)
    visible = depth == nearest[pixel]
    if visible.all():
        return pixel, face, weights, nearest.reshape(_SIZE, _SIZE)
    return pixel[visible], face[visible], weights[visible], nearest.reshape(_SIZE, _SIZE)


def _grid_points(points: np.ndarray, scale: float) -> np.ndarray:
    grid = np.asarray(points, dtype=np.float32) * scale
    grid[:, :2] += (scale - 1.0) * 0.5
    return grid


@dataclass(slots=True)
class FaceSurfaceReference:
    """Projected source texture coordinates and front depth in a small crop grid."""

    faces: np.ndarray
    depth: np.ndarray
    front: np.ndarray
    owners: np.ndarray

    @classmethod
    def from_points(cls, points: np.ndarray, grid_size: int) -> FaceSurfaceReference | None:
        indices = _triangles()
        if indices is None or not np.isfinite(points).all():
            return None
        faces = np.take(_grid_points(points, _SIZE / grid_size), indices, axis=0)
        pixels, owners, _, depth = _raster(faces)
        if not len(pixels):
            return None
        xy = faces[:, :, :2]
        front = _cross(xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]) < -1e-4
        owner_grid = np.full((_SIZE, _SIZE), -1, dtype=np.intp)
        owner_grid.flat[pixels] = owners
        return cls(faces, depth, front, owner_grid)

    def correct_motion(
        self, fallback: np.ndarray, points: np.ndarray, strength: float,
    ) -> np.ndarray | None:
        """Correct the inverse texture map where the same surface is visible in both frames."""
        indices = _triangles()
        if indices is None or not np.isfinite(points).all():
            return None
        grid_size = fallback.shape[0]
        scale = _SIZE / grid_size
        target = np.take(_grid_points(points, scale), indices, axis=0)
        pixels, faces, weights, nearest = _raster(target)
        if not len(pixels):
            return None
        source = np.einsum("ijk,ij->ik", np.take(self.faces, faces, axis=0), weights)
        shift = source[:, :2] - np.take(_PIXEL_XY, pixels, axis=0)

        # MediaPipe Z is relative. Compare source samples only within the source
        # observation, allowing a small tolerance for quantizing the depth grid.
        sx, sy = np.rint(source[:, :2]).astype(np.intp).T
        in_bounds = (sx >= 0) & (sx < _SIZE) & (sy >= 0) & (sy < _SIZE)
        source_pixel = sy.clip(0, _SIZE - 1), sx.clip(0, _SIZE - 1)
        depth = self.depth[source_pixel]
        owners = self.owners[source_pixel]
        # A rounded coordinate may land on the triangle across a shared edge.
        # Nearby but disconnected surfaces must still count as occluders.
        neighbors = _surface_neighbors(np.asarray(indices, dtype=np.intp).tobytes())
        same_surface = neighbors[faces, owners]
        keep = (
            self.front[faces] & in_bounds & same_surface & np.isfinite(depth)
            & (source[:, 2] <= depth + 1.5)
            & (np.maximum(np.abs(shift[:, 0]), np.abs(shift[:, 1])) <= 0.14 * _SIZE)
        )
        visible = np.zeros((_SIZE, _SIZE), np.uint8)
        visible.flat[pixels[keep]] = 255
        coverage = np.count_nonzero(visible) / np.count_nonzero(np.isfinite(nearest))
        confidence = min(1.0, max(0.0, (coverage - 0.5) / 0.3))
        if confidence == 0.0:
            return None

        # Blend corrections into the existing map near openings and the face edge.
        # Keep its native resolution outside the new surface rather than resizing it twice.
        small = cv2.resize(fallback, (_SIZE, _SIZE), interpolation=cv2.INTER_LINEAR)
        delta = np.zeros_like(small)
        selected = pixels[keep]
        delta.reshape(-1, 2)[selected] = shift[keep] / scale - small.reshape(-1, 2)[selected]
        feather = cv2.distanceTransform(visible, cv2.DIST_L2, cv2.DIST_MASK_3)
        delta *= (np.minimum(feather / 2.0, 1.0) * strength * confidence)[:, :, None]
        return fallback + cv2.resize(delta, (grid_size, grid_size), interpolation=cv2.INTER_LINEAR)
