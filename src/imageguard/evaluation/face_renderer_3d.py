"""Dense 3D triangle UV Z-buffer rasterizer and fast ROI compositing helpers.

Conventions
-----------
* Pixel coordinates use OpenCV image space (x right, y down) with integer
  coordinates at pixel centers, matching ``cv2.remap`` sampling.
* Depth is interpolated in target vertex Z and the *smaller* Z value wins.
  Both MediaPipe relative depth and camera Z-forward coordinates put nearer
  surfaces at smaller Z.
* Mesh winding is detected from the source projection when ``winding=0``
  (auto).  Front-facing triangles have a positive oriented signed area
  ``orientation * cross(e1, e2)_z``; back-facing or degenerate projections
  (``det <= det_epsilon``) are culled and never rasterized.
* The positive-Jacobian guard rejects reversed or collapsed source UVs
  before depth testing. Only interior target XY coordinates may relax
  toward the 1-ring mean. Diagnostics distinguish repaired and
  skipped folds from Jacobian failures in triangles that own output pixels.

The rasterizer is vectorised over candidate pixels with NumPy and samples the
source texture with OpenCV; there is no Python per-pixel loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(slots=True)
class FaceRenderResult:
    """Per-ROI rasterization output consumed by the compositor."""

    width: int
    height: int
    texture: np.ndarray
    mask: np.ndarray
    coverage: np.ndarray
    depth: np.ndarray
    owner: np.ndarray
    uv: np.ndarray
    normals: np.ndarray
    donor_normals: np.ndarray
    orientation: int
    triangle_count: int
    front_triangle_count: int
    rendered_triangle_count: int
    pixel_count: int
    jacobian_fold_count: int
    detected_fold_count: int
    repaired_fold_count: int
    skipped_fold_count: int
    backface_triangle_count: int
    repaired_vertex_count: int

    @property
    def fold_count(self) -> int:
        """Compatibility alias for the remaining Jacobian fold count."""
        return self.jacobian_fold_count

    def as_metadata(self) -> dict[str, int]:
        """Flat integer metadata for verification logs."""
        return {
            "orientation": int(self.orientation),
            "triangle_count": int(self.triangle_count),
            "front_triangle_count": int(self.front_triangle_count),
            "rendered_triangle_count": int(self.rendered_triangle_count),
            "pixel_count": int(self.pixel_count),
            "jacobian_fold_count": int(self.jacobian_fold_count),
            "detected_fold_count": int(self.detected_fold_count),
            "repaired_fold_count": int(self.repaired_fold_count),
            "skipped_fold_count": int(self.skipped_fold_count),
            "backface_triangle_count": int(self.backface_triangle_count),
            "repaired_vertex_count": int(self.repaired_vertex_count),
        }


def _signed_area(xy: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Twice each projected area, without a (faces, 3, 2) gather."""
    x, y = xy[:, 0], xy[:, 1]
    a, b, c = triangles.T
    x0, y0 = x[a], y[a]
    return (x[b] - x0) * (y[c] - y0) - (y[b] - y0) * (x[c] - x0)


def _project_attributes(
    attributes: np.ndarray, triangles: np.ndarray, face: np.ndarray,
    w1: np.ndarray, w2: np.ndarray,
) -> list[np.ndarray]:
    """Compute the two differences once per triangle, then sample contiguous planes."""
    corners = attributes[triangles]
    corners[:, 1:] -= corners[:, :1]
    planes = []
    for origin, edge1, edge2 in corners.transpose(2, 1, 0).copy():
        values = edge1[face]
        values *= w1
        values += origin[face]
        values += edge2[face] * w2
        planes.append(values)
    return planes


def _normalize_planes(planes: list[np.ndarray]) -> None:
    """Normalize the three visible components in place before scattering."""
    x, y, z = planes
    length = np.sqrt(x * x + y * y + z * z)
    length[length <= 1e-8] = np.inf
    for plane in planes:
        plane /= length


def _scatter_planes(
    planes: list[np.ndarray], pixel: np.ndarray, h: int, w: int,
) -> np.ndarray:
    out = np.zeros((len(planes), h * w), dtype=np.float32)
    for dst, plane in zip(out, planes, strict=True):
        dst[pixel] = plane
    return cv2.merge(tuple(out.reshape(len(planes), h, w)))


def _sample_roi(
    image: np.ndarray, uv: np.ndarray, mask: np.ndarray, border_mode: int,
) -> np.ndarray:
    """Sample the winning UVs in one remap for normal face sizes."""
    h, w = mask.shape
    out = np.zeros((h, w, image.shape[2]), dtype=image.dtype)
    x, y, width, height = cv2.boundingRect(mask)
    right, bottom = x + width, y + height
    # Each map dimension must be strictly smaller than SHRT_MAX.
    limit = 32766
    for top in range(y, bottom, limit):
        for left in range(x, right, limit):
            tile = np.s_[top : min(top + limit, bottom), left : min(left + limit, right)]
            # Transparent borders leave the destination unchanged.
            dst = np.zeros_like(out[tile]) if border_mode == cv2.BORDER_TRANSPARENT else None
            sampled = cv2.remap(
                image, uv[tile], None, cv2.INTER_LINEAR, dst=dst, borderMode=border_mode,
            )
            cv2.copyTo(sampled, mask[tile], dst=out[tile])
    return out


def _vertex_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals, accumulated in original face order."""
    a, b, c = triangles.T
    x, y, z = vertices.T
    x0, y0, z0 = x[a], y[a], z[a]
    ux, uy, uz = x[b] - x0, y[b] - y0, z[b] - z0
    vx, vy, vz = x[c] - x0, y[c] - y0, z[c] - z0
    cross = (uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx)
    normals = np.zeros((3, len(vertices)), dtype=np.float32)
    indices = triangles.ravel()
    for plane, weights in zip(normals, cross, strict=True):
        np.add.at(plane, indices, np.repeat(weights, 3))
    _normalize_planes(list(normals))
    return normals.T


def _vertex_edges(
    n_vertices: int, triangles: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return directed neighbours and pin open or non-manifold edges."""
    a = np.concatenate((triangles[:, 0], triangles[:, 1], triangles[:, 2]))
    b = np.concatenate((triangles[:, 1], triangles[:, 2], triangles[:, 0]))
    low = np.minimum(a, b).astype(np.int64, copy=False)
    high = np.maximum(a, b).astype(np.int64, copy=False)
    keys = low * max(n_vertices, 1) + high
    unique, counts = np.unique(keys, return_counts=True)
    low, high = np.divmod(unique, max(n_vertices, 1))
    pinned = np.zeros(n_vertices, dtype=bool)
    pinned[low[counts != 2]] = True
    pinned[high[counts != 2]] = True
    return np.concatenate((low, high)), np.concatenate((high, low)), pinned


def _repair_candidates(
    front: np.ndarray, triangles: np.ndarray, n_vertices: int,
) -> np.ndarray:
    """Vertices with at least one folded incident triangle and a valid majority."""
    folded_incident = np.bincount(triangles[~front].ravel(), minlength=n_vertices)
    total_incident = np.bincount(triangles.ravel(), minlength=n_vertices)
    return (folded_incident > 0) & (total_incident > 2 * folded_incident)


def _relax_projection(
    vertices: np.ndarray,
    triangles: np.ndarray,
    edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    movable: np.ndarray,
    front: np.ndarray,
    projected_area: np.ndarray,
    min_area: np.ndarray,
    orientation: int,
    epsilon: float,
) -> np.ndarray:
    """Accept only XY moves that open a fold without damaging its neighbours."""
    src, dst, pinned = edges
    movable = movable & ~pinned
    if not movable.any():
        return vertices
    degree = np.maximum(np.bincount(src, minlength=len(vertices)), 1)
    xy = vertices[:, :2]
    mean = np.empty_like(xy)
    for axis in range(2):
        sums = np.bincount(src, weights=xy[dst, axis], minlength=len(vertices))
        mean[:, axis] = sums / degree
    dx, dy = np.abs(mean - xy).T
    moving = movable & (np.maximum(dx, dy) > 1e-6)
    if not moving.any():
        return vertices

    # Simultaneous moves interact across shared edges. Recheck the whole
    # affected neighbourhood after every reduction, including withdrawals.
    a, b, c = triangles.T
    affected = moving[a] | moving[b] | moving[c]
    local = triangles[affected]
    valid = front[affected]
    floor = min_area[affected]
    proposal = vertices.copy()
    proposal[moving, :2] = mean[moving]
    for attempt in range(6):
        area = orientation * _signed_area(proposal, local)
        opened = ~valid & (area > epsilon)
        if not opened.any():
            return vertices
        useful = np.zeros(len(vertices), dtype=bool)
        useful[local[opened]] = True
        damaged = valid & ~((area > epsilon) & (area >= floor))
        if not damaged.any() and not (moving & ~useful).any():
            # Commit only the accepted neighbourhood. All other triangles
            # still have their original vertices, even after withdrawals.
            projected_area[affected] = area
            return proposal
        shrink = np.zeros(len(vertices), dtype=bool)
        shrink[local[damaged]] = True
        shrink &= moving
        if attempt < 3:
            proposal[shrink, :2] = (proposal[shrink, :2] + xy[shrink]) * 0.5
        else:
            useful[shrink] = False
        proposal[moving & ~useful, :2] = xy[moving & ~useful]
        moving &= useful
    return vertices


class FaceRenderer3D:
    """Rasterize a textured 3D triangle mesh into an ROI at native resolution."""

    def __init__(
        self,
        width: int = 320,
        height: int = 320,
        *,
        det_epsilon: float = 1e-4,
        max_repair_iterations: int = 8,
        winding: int = 0,
        border_mode: int = cv2.BORDER_REFLECT_101,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("ROI width and height must be positive")
        if det_epsilon < 0.0:
            raise ValueError("det_epsilon must be non-negative")
        if max_repair_iterations < 0:
            raise ValueError("max_repair_iterations must be non-negative")
        if winding not in (-1, 0, 1):
            raise ValueError("winding must be -1 (clockwise), 0 (auto) or +1")
        self.width = int(width)
        self.height = int(height)
        self.det_epsilon = float(det_epsilon)
        self.max_repair_iterations = int(max_repair_iterations)
        self.winding = int(winding)
        self.border_mode = int(border_mode)

    def _empty_result(
        self,
        *,
        texture_dtype: np.dtype,
        channels: int,
        triangle_count: int,
        orientation: int = 1,
        front_triangle_count: int = 0,
        detected_fold_count: int = 0,
        repaired_fold_count: int = 0,
        skipped_fold_count: int = 0,
        backface_triangle_count: int = 0,
        repaired_vertex_count: int = 0,
    ) -> FaceRenderResult:
        h, w = self.height, self.width
        return FaceRenderResult(
            width=w,
            height=h,
            texture=np.zeros((h, w, channels), dtype=texture_dtype),
            mask=np.zeros((h, w), dtype=np.uint8),
            coverage=np.zeros((h, w), dtype=np.float32),
            depth=np.full((h, w), np.inf, dtype=np.float32),
            owner=np.full((h, w), -1, dtype=np.int32),
            uv=np.zeros((h, w, 2), dtype=np.float32),
            normals=np.zeros((h, w, 3), dtype=np.float32),
            donor_normals=np.zeros((h, w, 3), dtype=np.float32),
            orientation=int(orientation),
            triangle_count=int(triangle_count),
            front_triangle_count=int(front_triangle_count),
            rendered_triangle_count=0,
            pixel_count=0,
            jacobian_fold_count=0,
            detected_fold_count=int(detected_fold_count),
            repaired_fold_count=int(repaired_fold_count),
            skipped_fold_count=int(skipped_fold_count),
            backface_triangle_count=int(backface_triangle_count),
            repaired_vertex_count=int(repaired_vertex_count),
        )

    def _prepare_orientation(
        self,
        target_xy: np.ndarray,
        source_xy: np.ndarray | None,
        triangles: np.ndarray,
    ) -> int:
        if self.winding:
            return self.winding
        reference = source_xy if source_xy is not None else target_xy
        area = _signed_area(reference, triangles)
        total = float(area.sum(dtype=np.float64))
        if abs(total) <= 1e-9 and source_xy is not None:
            total = float(_signed_area(target_xy, triangles).sum(dtype=np.float64))
        return 1 if total >= 0.0 else -1

    def _guard_folds(
        self,
        target: np.ndarray,
        triangles: np.ndarray,
        orientation: int,
        *,
        projected_area: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, int]]:
        """Repair local folds, updating the caller's oriented area scratch if supplied."""
        n_vertices = len(target)
        area = projected_area if projected_area is not None else orientation * _signed_area(target, triangles)
        front = area > self.det_epsilon
        initial_invalid = ~front
        metadata = {
            "detected_fold_count": 0,
            "repaired_fold_count": 0,
            "skipped_fold_count": 0,
            "backface_triangle_count": 0,
            "repaired_vertex_count": 0,
        }
        if not initial_invalid.any():
            return target, metadata

        if self.max_repair_iterations > 0 and front.any():
            candidates = _repair_candidates(front, triangles, n_vertices)
            a, b, c = triangles.T
            repairable = initial_invalid & (candidates[a] | candidates[b] | candidates[c])
            metadata["detected_fold_count"] = int(repairable.sum())
            if repairable.any():
                edges = _vertex_edges(n_vertices, triangles)
                # A valid triangle retains at least half its original area.
                # Preserve this floor across iterations, even after a repair.
                min_area = area * 0.5
                working = target
                for _ in range(self.max_repair_iterations):
                    proposal = _relax_projection(
                        working, triangles, edges, candidates, front, area, min_area, orientation, self.det_epsilon,
                    )
                    if proposal is working:
                        break
                    working = proposal
                    min_area[~front] = area[~front] * 0.5
                    front = area > self.det_epsilon
                    if front.all():
                        break
                    candidates &= _repair_candidates(front, triangles, n_vertices)
                metadata["repaired_vertex_count"] = int(np.any(working != target, axis=1).sum())
                target = working
                metadata["repaired_fold_count"] = int((repairable & front).sum())
                metadata["skipped_fold_count"] = int((repairable & ~front).sum())
                metadata["backface_triangle_count"] = int(
                    (initial_invalid & ~repairable & ~front).sum()
                )
                return target, metadata

        metadata["backface_triangle_count"] = int(initial_invalid.sum())
        return target, metadata

    def render(
        self,
        target_vertices: np.ndarray,
        triangles: np.ndarray,
        *,
        source_vertices: np.ndarray | None = None,
        source_texture: np.ndarray | None = None,
        source_uv: np.ndarray | None = None,
    ) -> FaceRenderResult | None:
        """Render ``target_vertices`` into this renderer's ROI.

        ``target_vertices`` are (N, 3) coordinates in ROI pixel space.  The same
        topology ``triangles`` (M, 3) indexes both meshes.  ``source_vertices``
        are the mesh at the source pose, in source texture pixel coordinates
        (x, y) with depth (z); ``source_uv`` optionally overrides the source
        texture sampling coordinates. Without either source, sampling
        follows the repaired target (identity UV). Returns ``None`` for
        malformed or non-finite input.
        """
        target = np.asarray(target_vertices, dtype=np.float32)
        tri = np.asarray(triangles)
        if target.ndim != 2 or target.shape[1] != 3 or not np.isfinite(target).all():
            return None
        if tri.ndim != 2 or tri.shape[1] != 3 or tri.size == 0 or tri.dtype.kind not in "iu":
            return None
        tri = tri.astype(np.intp, copy=False)
        n_vertices = len(target)
        if tri.min() < 0 or tri.max() >= n_vertices:
            return None
        h, w = self.height, self.width

        texture_input: np.ndarray | None = None
        if source_texture is not None:
            texture_input = np.asarray(source_texture)
            if (
                texture_input.ndim != 3
                or texture_input.shape[2] not in (3, 4)
                or texture_input.shape[0] < 1
                or texture_input.shape[1] < 1
            ):
                return None
            if texture_input.dtype.kind == "f" and not np.isfinite(texture_input).all():
                return None
            if texture_input.dtype.kind == "f":
                texture_dtype = np.dtype(np.float32)
                channels = texture_input.shape[2]
                texture_input = texture_input.astype(np.float32, copy=False)
            else:
                texture_dtype = np.dtype(np.uint8)
                channels = texture_input.shape[2]
                if texture_input.dtype != np.uint8:
                    texture_input = np.clip(texture_input, 0, 255).astype(np.uint8)
        else:
            texture_dtype = np.dtype(np.float32)
            channels = 3

        source: np.ndarray | None = None
        if source_vertices is not None:
            source = np.asarray(source_vertices, dtype=np.float32)
            if source.shape != target.shape or not np.isfinite(source).all():
                return None
        uv_vertices = None
        if source_uv is not None:
            uv_vertices = np.asarray(source_uv, dtype=np.float32)
            if uv_vertices.shape != (n_vertices, 2) or not np.isfinite(uv_vertices).all():
                return None
        elif source is not None:
            uv_vertices = source[:, :2]

        source_xy = source[:, :2] if source is not None else None
        orientation = self._prepare_orientation(target[:, :2], source_xy, tri)
        # det(dUV/dXY) is the ratio of signed UV and projected triangle
        # areas. Moving a target vertex cannot fix a bad texture projection.
        # Exclude it from the repair neighbourhood and the depth competition,
        # while keeping original triangle ids for the owner map.
        usable = np.ones(len(tri), dtype=bool)
        if uv_vertices is not None:
            uv_area = orientation * _signed_area(uv_vertices, tri)
            usable = np.isfinite(uv_area) & (uv_area > self.det_epsilon)
        area = orientation * _signed_area(target, tri)
        if usable.all():
            working, meta = self._guard_folds(target, tri, orientation, projected_area=area)
        else:
            active_area = area[usable]
            working, meta = self._guard_folds(target, tri[usable], orientation, projected_area=active_area)
            if working is not target:
                area[usable] = active_area
                # Rejected UVs cannot participate in repair, but can share a
                # moved vertex. Count their facing direction after repair.
                area[~usable] = orientation * _signed_area(working, tri[~usable])
        if uv_vertices is None:
            uv_vertices = working[:, :2]
            uv_area = area
        facing = np.isfinite(area) & (area > self.det_epsilon)
        skipped = int(np.count_nonzero(facing & ~usable))
        meta["detected_fold_count"] += skipped
        meta["skipped_fold_count"] += skipped
        front = facing & usable
        front_indices = np.flatnonzero(front)
        meta["backface_triangle_count"] = len(tri) - len(front_indices) - meta["skipped_fold_count"]
        metadata_counts = {
            "triangle_count": len(tri),
            "orientation": orientation,
            "front_triangle_count": len(front_indices),
            **meta,
        }
        if not len(front_indices):
            return self._empty_result(
                texture_dtype=texture_dtype,
                channels=channels,
                **metadata_counts,
            )

        p = working[tri[front_indices]]
        xy = p[:, :, :2]
        x0, y0 = xy[:, 0, 0], xy[:, 0, 1]
        x1, y1 = xy[:, 1, 0], xy[:, 1, 1]
        x2, y2 = xy[:, 2, 0], xy[:, 2, 1]
        e1x, e1y = x1 - x0, y1 - y0
        e2x, e2y = x2 - x0, y2 - y0
        raw_area = orientation * area[front_indices]

        # Pixel centers are integer coordinates, so the tight integer bounds
        # ceil(min)..floor(max) never clip an inside sample.
        left = np.clip(np.ceil(np.minimum(np.minimum(x0, x1), x2)), 0, w).astype(np.int32)
        right = np.clip(np.floor(np.maximum(np.maximum(x0, x1), x2)), -1, w - 1).astype(np.int32)
        top = np.clip(np.ceil(np.minimum(np.minimum(y0, y1), y2)), 0, h).astype(np.int32)
        bottom = np.clip(np.floor(np.maximum(np.maximum(y0, y1), y2)), -1, h - 1).astype(np.int32)
        box_w = np.maximum(right - left + 1, 0)
        box_h = np.maximum(bottom - top + 1, 0)
        counts = box_w * box_h
        if not counts.any():
            return self._empty_result(
                texture_dtype=texture_dtype,
                channels=channels,
                **metadata_counts,
            )

        face = np.repeat(np.arange(len(front_indices), dtype=np.intp), counts)
        total_candidates = int(counts.sum(dtype=np.int64))
        offsets = np.arange(total_candidates, dtype=np.int32)
        starts = (np.cumsum(counts, dtype=np.int64) - counts).astype(np.int32)
        offsets -= starts[face]
        row, col = np.divmod(offsets, box_w[face])
        col += left[face]
        row += top[face]
        del offsets

        dx = col.astype(np.float32) - x0[face]
        dy = row.astype(np.float32) - y0[face]
        inv_area = (np.float32(1.0) / raw_area)[face]
        u = (dx * e2y[face] - dy * e2x[face]) * inv_area
        v = (e1x[face] * dy - e1y[face] * dx) * inv_area
        tolerance = 1e-5
        inside = (u >= -tolerance) & (v >= -tolerance) & ((u + v) <= 1.0 + tolerance)
        if not inside.any():
            return self._empty_result(
                texture_dtype=texture_dtype,
                channels=channels,
                **metadata_counts,
            )
        selected = np.flatnonzero(inside)
        face = face[selected]
        col = col[selected]
        row = row[selected]
        w1 = u[selected]
        w2 = v[selected]
        w0 = np.float32(1.0) - w1 - w2
        pixel = (row * np.int32(w) + col).astype(np.intp)
        z0 = p[:, 0, 2]
        z1 = p[:, 1, 2]
        z2 = p[:, 2, 2]
        depth = w0 * z0[face] + w1 * z1[face] + w2 * z2[face]

        z_buffer = np.full(h * w, np.inf, dtype=np.float32)
        np.minimum.at(z_buffer, pixel, depth)
        visible = depth == z_buffer[pixel]
        if not visible.all():
            pixel = pixel[visible]
            face = face[visible]
            w1 = w1[visible]
            w2 = w2[visible]
        if not len(pixel):
            return self._empty_result(
                texture_dtype=texture_dtype,
                channels=channels,
                **metadata_counts,
            )

        tri_vertices = tri[front_indices]
        target_vertex_normals = _vertex_normals(working, tri_vertices)
        if source is not None:
            source_vertex_normals = _vertex_normals(source, tri_vertices)
            attributes = np.concatenate(
                (uv_vertices, target_vertex_normals, source_vertex_normals), axis=1,
            )
        else:
            attributes = np.concatenate(
                (uv_vertices, target_vertex_normals), axis=1,
            )
        planes = _project_attributes(attributes, tri_vertices, face, w1, w2)
        uv = _scatter_planes(planes[:2], pixel, h, w)
        _normalize_planes(planes[2:5])
        normals = _scatter_planes(planes[2:5], pixel, h, w)
        if source is not None:
            _normalize_planes(planes[5:8])
            donor_normals = _scatter_planes(planes[5:8], pixel, h, w)
        else:
            donor_normals = normals.copy()

        owner_flat = np.full(h * w, -1, dtype=np.int32)
        owner_flat[pixel] = front_indices[face]
        covered = owner_flat.reshape(h, w) >= 0
        mask = covered.astype(np.uint8) * 255
        if texture_input is None:
            texture = np.zeros((h, w, channels), dtype=texture_dtype)
        else:
            texture = _sample_roi(texture_input, uv, mask, self.border_mode)
        pixel_count = int(np.count_nonzero(mask))
        owners = np.flatnonzero(np.bincount(owner_flat[covered.ravel()]))
        jacobian = uv_area[owners].astype(np.float64) / area[owners]
        return FaceRenderResult(
            width=w,
            height=h,
            texture=texture,
            mask=mask,
            coverage=covered.astype(np.float32),
            depth=z_buffer.reshape(h, w),
            owner=owner_flat.reshape(h, w),
            uv=uv,
            normals=normals,
            donor_normals=donor_normals,
            orientation=orientation,
            triangle_count=metadata_counts["triangle_count"],
            front_triangle_count=metadata_counts["front_triangle_count"],
            rendered_triangle_count=len(owners),
            pixel_count=pixel_count,
            jacobian_fold_count=int(np.count_nonzero(~(jacobian > 0))),
            detected_fold_count=metadata_counts["detected_fold_count"],
            repaired_fold_count=metadata_counts["repaired_fold_count"],
            skipped_fold_count=metadata_counts["skipped_fold_count"],
            backface_triangle_count=metadata_counts["backface_triangle_count"],
            repaired_vertex_count=metadata_counts["repaired_vertex_count"],
        )


def _as_float_image(image: np.ndarray) -> np.ndarray:
    if image.dtype.kind == "f":
        return image.astype(np.float32, copy=False)
    return image.astype(np.float32)


def _write_blend_output(
    result: np.ndarray,
    reference_dtype: np.dtype,
    out: np.ndarray | None,
) -> np.ndarray:
    if reference_dtype == np.uint8:
        result = cv2.convertScaleAbs(np.clip(result, 0.0, 255.0))
    elif reference_dtype.kind == "f":
        result = result.astype(reference_dtype, copy=False)
    else:
        result = np.clip(np.rint(result), 0.0, 255.0).astype(reference_dtype)
    if out is None:
        return result
    if out.shape != result.shape:
        raise ValueError("out must match the blended ROI shape")
    if out.dtype == result.dtype:
        np.copyto(out, result)
    else:
        np.copyto(out, result, casting="unsafe")
    return out


class BlendWorkspace:
    """Scratch space owned by one serial compositor, never shared across streams."""

    def __init__(self) -> None:
        self._buffer: np.ndarray | None = None

    def borrow(self, h: int, w: int) -> np.ndarray | None:
        # Bucket by area, so small changes in aspect ratio do not reallocate.
        # Three BGR float planes use at most 18 MiB per active compositor.
        pixels = h * w
        if pixels > 512 * 1024:
            return None
        if self._buffer is None or self._buffer.shape[1] < pixels:
            capacity = ((pixels + 16383) // 16384) * 16384
            self._buffer = np.empty((3, capacity, 3), np.float32)
        return self._buffer[:, :pixels].reshape(3, h, w, 3)


def _pyr_low(image: np.ndarray, sigma: float, *, dst: np.ndarray | None = None) -> np.ndarray:
    h, w = image.shape[:2]
    if min(h, w) >= 8:
        small = cv2.pyrDown(image)
        if sigma > 0.0:
            small = cv2.GaussianBlur(small, (0, 0), sigma)
        return cv2.pyrUp(small, dstsize=(w, h), dst=dst)
    if sigma > 0.0:
        return cv2.GaussianBlur(image, (0, 0), max(sigma, 0.5))
    return image.copy()


def fast_two_band_blend_roi(
    donor: np.ndarray,
    camera: np.ndarray,
    mask: np.ndarray,
    *,
    out: np.ndarray | None = None,
    workspace: BlendWorkspace | None = None,
    low_sigma: float = 1.0,
    mask_sigma: float = 1.2,
    high_contrast: float = 2.0,
) -> np.ndarray:
    """Two-band Laplacian-style pyramid blend replacing ``cv2.blendLinear``.

    The low-frequency band is split with ``pyrDown -> GaussianBlur -> pyrUp``
    and blended through a low-resolution mask.  The high-frequency band uses a
    contrast-sharpened mask so texture edges stay crisp near the boundary
    instead of being attenuated across the whole feather.  Pixels with
    ``mask <= 0`` reproduce the camera ROI exactly and pixels with
    ``mask >= 1`` reproduce the donor ROI exactly.
    """
    donor_arr = np.asarray(donor)
    camera_arr = np.asarray(camera)
    if donor_arr.shape != camera_arr.shape:
        raise ValueError("donor and camera ROIs must have the same shape")
    if donor_arr.ndim not in (2, 3):
        raise ValueError("ROI arrays must be 2-D or 3-D")
    h, w = donor_arr.shape[:2]
    mask_arr = np.asarray(mask)
    if mask_arr.ndim == 3 and mask_arr.shape[2] == 1:
        mask_arr = mask_arr[:, :, 0]
    if mask_arr.shape != (h, w):
        raise ValueError("mask must have shape (H, W)")
    if mask_arr.dtype == np.uint8:
        m = mask_arr.astype(np.float32) * np.float32(1.0 / 255.0)
    elif (
        mask_arr.dtype == np.float32 and min(h, w) >= 8
        and cv2.checkRange(mask_arr, minVal=0.0, maxVal=1.0 + float(np.finfo(np.float32).eps))[0]
    ):
        # checkRange excludes its upper bound. Include 1 but no larger float.
        # Only borrow when pyrDown will give the low band its own storage.
        m = mask_arr
    else:
        m = mask_arr.astype(np.float32)
        np.clip(m, 0.0, 1.0, out=m)
        if not np.isfinite(m).all():
            m = np.nan_to_num(m, nan=0.0, posinf=1.0, neginf=0.0)
    reference_dtype = donor_arr.dtype
    if m.max(initial=0.0) <= 0.0:
        basis = camera_arr.astype(np.float32)
        if out is not None and out.shape == basis.shape and out.dtype == camera_arr.dtype:
            np.copyto(out, camera_arr)
            return out
        return _write_blend_output(basis, reference_dtype, out)
    if m.min(initial=1.0) >= 1.0:
        basis = donor_arr.astype(np.float32)
        if out is not None and out.shape == basis.shape and out.dtype == donor_arr.dtype:
            np.copyto(out, donor_arr)
            return out
        return _write_blend_output(basis, reference_dtype, out)

    if min(h, w) < 4:
        a = _as_float_image(donor_arr)
        b = _as_float_image(camera_arr)
        if a.ndim == 3:
            out_f = a * m[:, :, None] + b * (1.0 - m[:, :, None])
        else:
            out_f = a * m + b * (1.0 - m)
        return _write_blend_output(out_f, reference_dtype, out)

    m_small = cv2.pyrDown(m) if min(h, w) >= 8 else m
    if mask_sigma > 0.0:
        m_small = cv2.GaussianBlur(
            m_small, (0, 0), mask_sigma if min(h, w) >= 8 else max(mask_sigma, 0.5),
        )
    m_low = (
        cv2.pyrUp(m_small, dstsize=(w, h))
        if min(h, w) >= 8
        else m_small
    )
    np.clip(m_low, 0.0, 1.0, out=m_low)
    if high_contrast == 2.0:
        # Default high band: 2 * (m - 0.5) + 0.5 in a single pass.
        m_high = cv2.addWeighted(m, 2.0, m, 0.0, -0.5)
    else:
        m_high = m - 0.5
        m_high *= np.float32(high_contrast)
        m_high += 0.5
    np.clip(m_high, 0.0, 1.0, out=m_high)
    # On tiny inputs with no blur m_low aliases m, needed for endpoint tests.
    mask_delta = np.subtract(m_low, m_high, out=m_low if m_low is not m else None)
    if donor_arr.dtype == camera_arr.dtype == np.uint8 and donor_arr.shape[2:] == (3,):
        # The pyramid is linear. Filter one signed difference instead of two
        # images. Pin the weights before expanding them into BGR channels.
        fixed = (m <= 0) | (m >= 1)
        if high_contrast != 2.0:  # The default already clips to 0 and 1 here.
            np.copyto(m_high, m, where=fixed)
        np.copyto(mask_delta, 0, where=fixed)
        buffers = workspace.borrow(h, w) if workspace is not None and min(h, w) >= 8 else None
        diff, low_diff, gain = buffers if buffers is not None else (None, None, None)
        diff = cv2.subtract(donor_arr, camera_arr, dst=diff, dtype=cv2.CV_32F)
        low_diff = _pyr_low(diff, low_sigma, dst=low_diff)
        gain = cv2.merge((m_high,) * 3, dst=gain)
        cv2.multiply(diff, gain, dst=diff)
        cv2.merge((mask_delta,) * 3, dst=gain)
        cv2.multiply(low_diff, gain, dst=low_diff)
        cv2.add(diff, low_diff, dst=diff)
        if (
            out is not None and out.shape == donor_arr.shape and out.dtype == np.uint8
            and out.flags.writeable and out.strides[1:] == (3, 1) and out.strides[0] >= w * 3
            and not np.may_share_memory(out, camera_arr)
        ):
            cv2.add(diff, camera_arr, dst=out, dtype=cv2.CV_8U)
            return out
        blended = cv2.add(diff, camera_arr, dtype=cv2.CV_8U)
        if out is None:
            return blended
        if out.shape != blended.shape:
            raise ValueError("out must match the blended ROI shape")
        np.copyto(out, blended, casting="unsafe")
        return out

    a = _as_float_image(donor_arr)
    b = _as_float_image(camera_arr)
    low_a = _pyr_low(a, low_sigma)
    low_b = _pyr_low(b, low_sigma)
    diff = a - b
    low_diff = low_a - low_b
    if a.ndim == 3:
        high_gain = m_high[:, :, None]
        low_gain = mask_delta[:, :, None]
    else:
        high_gain = m_high
        low_gain = mask_delta
    # out = b + m_high * (a - b) + (m_low - m_high) * (low_a - low_b)
    result = diff
    result *= high_gain
    low_diff *= low_gain
    result += low_diff
    result += b
    zero = m <= 0.0
    if zero.any():
        result[zero] = b[zero]
    one = m >= 1.0
    if one.any():
        result[one] = a[one]
    return _write_blend_output(result, reference_dtype, out)


def transfer_sensor_micrograin(
    donor: np.ndarray,
    camera: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    strength: float = 0.35,
    limit: float = 6.0,
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Transfer lightweight high-frequency sensor grain from camera to donor.

    Deterministic and RNG-free: extracts the camera grain residual against a
    small Gaussian low-pass, soft-limits it so edges are not copied, and adds
    it to the donor inside ``mask``.
    """
    donor_arr = np.asarray(donor)
    camera_arr = np.asarray(camera)
    if donor_arr.shape != camera_arr.shape:
        raise ValueError("donor and camera ROIs must have the same shape")
    if donor_arr.ndim not in (2, 3):
        raise ValueError("ROI arrays must be 2-D or 3-D")
    h, w = donor_arr.shape[:2]
    if mask is None:
        m = np.ones((h, w), dtype=np.float32)
    else:
        mask_arr = np.asarray(mask)
        if mask_arr.ndim == 3 and mask_arr.shape[2] == 1:
            mask_arr = mask_arr[:, :, 0]
        if mask_arr.shape != (h, w):
            raise ValueError("mask must have shape (H, W)")
        if mask_arr.dtype == np.uint8:
            m = mask_arr.astype(np.float32) * np.float32(1.0 / 255.0)
        else:
            m = mask_arr.astype(np.float32)
        m = np.nan_to_num(np.clip(m, 0.0, 1.0), nan=0.0)
    reference_dtype = donor_arr.dtype
    if not np.any(m > 0.0) or strength <= 0.0:
        if out is not None and out.shape == donor_arr.shape and out.dtype == donor_arr.dtype:
            np.copyto(out, donor_arr)
            return out
        return _write_blend_output(donor_arr.astype(np.float32), reference_dtype, out)

    cam_f = _as_float_image(camera_arr)
    donor_f = _as_float_image(donor_arr)
    low = cv2.GaussianBlur(cam_f, (5, 5), 1.0)
    grain = cam_f - low
    if limit > 0.0:
        grain = np.clip(grain, -limit, limit)
    if donor_f.ndim == 3:
        gain = (m * np.float32(strength))[:, :, None]
    else:
        gain = m * np.float32(strength)
    result = donor_f + grain * gain
    result = np.nan_to_num(result, nan=0.0, posinf=255.0, neginf=0.0)
    return _write_blend_output(result, reference_dtype, out)
