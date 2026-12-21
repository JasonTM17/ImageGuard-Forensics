"""Render a single capture with a same-frame mesh and generated crop."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from imageguard.evaluation.face_3dmm import Unified3DTracker
from imageguard.evaluation.face_mesh import (
    FaceBox,
    _view_from_face_transform,
    can_seed_foreground,
    matches_foreground_box,
)
from imageguard.evaluation.live_metric_pose import matched_pose
from imageguard.evaluation.live_swap_process import LiveSwapProcess
from imageguard.evaluation.tracker_compositor import FaceTrackerCompositor


@dataclass(slots=True)
class LiveForeground:
    """Preserve spatial continuity and allow reacquisition after a sustained loss."""

    box: FaceBox | None = None
    missed: int = 0

    def accept(self, box: FaceBox | None, shape: tuple[int, ...]) -> bool:
        if box is None:
            self.missed += 1
            if self.missed >= 12:
                self.box = None
            return False
        self.missed = 0
        if self.box is None:
            if not can_seed_foreground(box, shape):
                return False
        elif not matches_foreground_box(self.box, box):
            return False
        self.box = box
        return True


def render_metric_frame(
    frame: np.ndarray,
    tracker: Unified3DTracker,
    process: LiveSwapProcess,
    compositor: FaceTrackerCompositor,
    *,
    timestamp_ms: int | None = None,
    foreground: LiveForeground | None = None,
) -> np.ndarray | None:
    """Return only a successful paste. The caller owns the waiting image."""
    if foreground is None:
        foreground = LiveForeground()
    result = tracker.detect(frame, foreground=foreground.box, timestamp_ms=timestamp_ms)
    if not foreground.accept(result[0][0] if result is not None else None, frame.shape) or result is None:
        compositor.reset()
        return None
    detection, mesh = result
    if mesh.shape not in ((468, 2), (478, 2)):
        # The surface renderer indexes MediaPipe contours. Native 68/106
        # point layouts are valid pose measurements, not a dense surface.
        compositor.reset()
        return None
    observation = tracker.last_observation
    pose = matched_pose(observation, mesh)
    if pose is None or observation is None:
        compositor.reset()
        return None
    crop, meta = process.swap(
        frame, crop_only=True, mesh_landmarks=mesh, face_detection=detection, metric_pose=pose,
    )
    if (crop is None or not meta.get("swapped") or meta.get("alignment_method") != "3d_metric"
            or any(meta.get(key) is None for key in ("face_crop", "crop_mask", "crop_mat"))):
        compositor.reset()
        return None
    view = _view_from_face_transform(observation.pose_matrix)
    depth = None
    if observation.vertices is not None:
        # The compositor expects a pixel depth with nearer samples smaller.
        scale = frame.shape[1] / -float(observation.translation[2])
        depth = ((observation.translation[2] - observation.vertices[:, 2]) * scale).astype(np.float32)
    compositor.update(
        crop, np.asarray(meta["landmarks"], np.float32),
        mesh_landmarks=mesh, mesh_depth=depth, mesh_view=view,
        **{name: meta.get(name) for name in (
            "face_crop", "crop_mat", "crop_mask", "crop_rim", "motion_ref", "crop_fit_offsets",
            "generated_lip_opening", "generated_anchors", "generated_mesh",
        )},
    )
    output, state = compositor.composite(
        frame, detection[2], mesh_landmarks=mesh, mesh_current=True,
        mesh_depth=depth, mesh_view=view, frame_sync=True,
    )
    if state != "pasted" or np.shares_memory(frame, output):
        return None
    return output
