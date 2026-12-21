"""Small, frame-local pose packet for the optional Studio 3D crop."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from imageguard.evaluation.face_3dmm import (
    FaceObservation3D,
    align_face_3d_metric,
    rotation_to_euler_deg,
)


def metric_pose_enabled() -> bool:
    return os.getenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v1").strip().lower() == "v2"


def donor_neutralization_enabled() -> bool:
    return os.getenv("IMAGEGUARD_LIVE_NEUTRALIZE_DONOR", "1" if metric_pose_enabled() else "0") == "1"


@dataclass(frozen=True, slots=True)
class LiveMetricPose:
    """Rigid transform and five camera anchors with an optional capture clock."""

    rotation: np.ndarray
    translation: np.ndarray
    anchors: np.ndarray
    captured_at: float | None = None

    @classmethod
    def from_observation(cls, obs: FaceObservation3D | None) -> LiveMetricPose | None:
        if obs is None or obs.anchors is None or obs.anchors.shape != (5, 3):
            return None
        if (not np.isfinite(obs.anchors).all()
                or not np.isfinite(obs.rotation).all()
                or not np.isfinite(obs.translation).all()
                or np.any(obs.anchors[:, 2] >= 0)
                or obs.translation[2] >= 0 or obs.rotation[2, 2] <= 0):
            return None
        return cls(obs.rotation.copy(), obs.translation.copy(), obs.anchors.copy())

    @property
    def gate_yaw(self) -> float:
        # The legacy OpenCV gate uses +Z away from the viewer, +Y down.
        return -rotation_to_euler_deg(self.rotation)[1]

    def crop(
        self, points: np.ndarray, template: np.ndarray, size: int, frame_shape: tuple[int, ...],
    ) -> tuple[np.ndarray, float] | None:
        """Reject a stale pose or a different foreground before using its angle."""
        try:
            height, width = frame_shape[:2]
            if (
                not np.isfinite(width) or not np.isfinite(height)
                or float(width) <= 0.0 or float(height) <= 0.0
            ):
                return None
            matrix, meta = align_face_3d_metric(
                points, rotation=self.rotation, translation=self.translation,
                anchors_3d=self.anchors, template=template, output_size=size,
                focal_length=float(width),
                principal_point=(float(width) * 0.5, float(height) * 0.5),
            )
        except (TypeError, ValueError, IndexError):
            return None
        if meta.get("method") != "3d_metric" or not np.isfinite(matrix).all():
            return None
        error = float(meta.get("reprojection_error_px", np.inf))
        # The 3D and 2D eye centres are averages of two corners. Perspective
        # division can move their mean slightly, even in a matched frame.
        if not 0 <= error <= 2.0:
            return None
        return matrix, error


def matched_pose(
    obs: FaceObservation3D | None, mesh: np.ndarray | None,
) -> LiveMetricPose | None:
    if obs is None or mesh is None or not np.array_equal(obs.landmarks_2d, mesh):
        return None
    return LiveMetricPose.from_observation(obs)
