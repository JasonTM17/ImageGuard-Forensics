"""Local live demonstration. No virtual camera output or recording."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class FaceComparison:
    """Neural inference owns the swapper. Only the preview worker owns tracking."""

    def __init__(self, donor: Path, *, single: bool, goal: str):
        self.donor = donor
        self.single = single
        self.goal = goal
        self.engine = ""
        self.tracker = None
        self.current = None

    def prepare(self) -> None:
        from imageguard.evaluation.swap_goals import build_swapper

        image = cv2.imdecode(np.fromfile(str(self.donor), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Ảnh nguồn không hợp lệ")
        self.swapper, _ = build_swapper(self.goal, allow_fallback=False)
        embedding, _ = self.swapper.source_identity(image)
        self.source = {"embedding": embedding}
        self.engine = self.swapper.model

    def generate(self, target: np.ndarray):
        try:
            output, meta = self.swapper.swap_realtime(
                target.copy(), self.source, quality="fast", boost=1
            )
        except ValueError:
            return None
        if not meta.get("mask_area_frac") or np.array_equal(output, target):
            return None
        return output, np.asarray(meta["landmarks"], dtype=np.float32)

    def render(self, target: np.ndarray, texture) -> np.ndarray | None:
        from imageguard.evaluation.tracker_compositor import FaceTrackerCompositor
        from imageguard.forensics.ml.face_detect import detect_primary_face_details

        detection = detect_primary_face_details(target, detect_max_side=480)
        if detection is None:
            return None
        if self.tracker is None:
            self.tracker = FaceTrackerCompositor(coherent_3d_mode=False, smooth=True)
        if texture is not self.current:
            self.tracker.update(*texture)
            self.current = texture
        output, state = self.tracker.composite(target.copy(), detection[2])
        if state != "pasted" or np.array_equal(output, target):
            return None
        return output
