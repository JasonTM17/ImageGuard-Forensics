"""Local live demonstration. No virtual camera output or recording."""

from __future__ import annotations

import logging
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
        self._crop_meta = None

    def prepare(self) -> None:
        from imageguard.evaluation.eye_detail import prepare_donor_eye_detail
        from imageguard.evaluation.neural_swap import _generator_template
        from imageguard.evaluation.swap_goals import build_swapper

        image = cv2.imdecode(np.fromfile(str(self.donor), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Ảnh nguồn không hợp lệ")
        self.swapper, _ = build_swapper(self.goal, allow_fallback=False)
        embedding, _ = self.swapper.source_identity(image)
        self.source = {"embedding": embedding}
        self.engine = self.swapper.model
        try:
            detail_size = 128 if self.engine == "inswapper" else 256
            donor_eye_detail = prepare_donor_eye_detail(
                image, _generator_template(self.engine, 1), size=detail_size
            )
            if donor_eye_detail is not None:
                self.source["donor_eye_detail"] = donor_eye_detail
        except Exception:
            logging.getLogger(__name__).debug("Donor eye detail skipped", exc_info=True)

    def generate(self, target: np.ndarray):
        try:
            # swap_realtime only reads the camera frame and returns its own
            # copy, so an extra full-resolution copy here is wasted bandwidth.
            output, meta = self.swapper.swap_realtime(
                target, self.source, quality="fast", boost=1
            )
        except ValueError:
            return None
        if (
            not isinstance(output, np.ndarray)
            or not meta.get("mask_area_frac")
            or np.array_equal(output, target)
        ):
            return None
        fc = meta.get("face_crop")
        cm = meta.get("crop_mat")
        cmask = meta.get("crop_mask")
        if fc is not None and cm is not None and cmask is not None:
            self._crop_meta = (id(output), fc, cm, cmask)
        else:
            self._crop_meta = None
        return output, np.asarray(meta["landmarks"], dtype=np.float32)

    def render(self, target: np.ndarray, texture) -> np.ndarray | None:
        from imageguard.evaluation.tracker_compositor import FaceTrackerCompositor
        from imageguard.forensics.ml.face_detect import detect_primary_face_details

        detection = detect_primary_face_details(target, detect_max_side=480)
        if detection is None:
            return None
        if self.tracker is None:
            self.tracker = FaceTrackerCompositor(
                coherent_3d_mode=True, smooth=True, fade_seconds=0.0, live_relight=True
            )
        if texture is not self.current:
            crop_meta = getattr(self, "_crop_meta", None)
            if (
                isinstance(self.tracker, FaceTrackerCompositor)
                and crop_meta is not None
                and crop_meta[0] == id(texture[0])
            ):
                _, fc, cm, cmask = crop_meta
                self.tracker.update(
                    texture[0],
                    texture[1],
                    face_crop=fc,
                    crop_mat=cm,
                    crop_mask=cmask,
                )
            else:
                self.tracker.update(*texture)
            self.current = texture
        # composite copies the camera frame into its own output buffer.
        output, state = self.tracker.composite(target, detection[2])
        if state != "pasted" or np.array_equal(output, target):
            return None
        return output
