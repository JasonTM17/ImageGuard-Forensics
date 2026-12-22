"""Local live demonstration. No virtual camera output or recording."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


class ComparisonError(RuntimeError):
    """Actionable display message with no runtime diagnostics."""


@dataclass(frozen=True, slots=True)
class ModelFrame:
    original: np.ndarray
    output: np.ndarray
    label: str


class FaceComparison:
    """Dual comparisons use complete model frames. Single previews use tracking."""

    def __init__(
        self, donor: Path, *, single: bool, goal: str, provider: str = "auto",
        preserve_glasses: bool = True, enhance: bool = False,
    ):
        self.donor = donor
        self.single = single
        self.goal = goal
        self.provider = provider
        self.preserve_glasses = preserve_glasses
        self.enhance = enhance
        self.engine = ""
        self.tracker = None
        self.current = None
        self._crop_meta = None

    def prepare(self) -> None:
        import os

        from imageguard.evaluation.eye_detail import prepare_donor_eye_detail
        from imageguard.evaluation.neural_swap import (
            SWAP_PROVIDER_ENV,
            _generator_template,
            active_session_providers,
            normalize_swap_model,
            unload_swap_sessions,
        )
        from imageguard.evaluation.swap_goals import SWAP_PRESETS, build_swapper

        image = cv2.imdecode(np.fromfile(str(self.donor), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Ảnh nguồn không hợp lệ")
        prov = str(self.provider or "auto").strip().lower()
        if prov == "trt":
            prov = "tensorrt"
        if prov in {"auto", "cpu", "cuda", "tensorrt"}:
            # Ensure build_swapper/_session_providers() never silently defaults to CPU.
            os.environ[SWAP_PROVIDER_ENV] = prov
        expected: str | None = None
        if prov == "cuda":
            expected = "CUDAExecutionProvider"
        elif prov == "cpu":
            expected = "CPUExecutionProvider"
        elif prov == "tensorrt":
            expected = "TensorrtExecutionProvider"
        elif prov == "auto":
            try:
                import onnxruntime as ort

                if "CUDAExecutionProvider" in ort.get_available_providers():
                    expected = "CUDAExecutionProvider"
            except (ImportError, OSError, RuntimeError):
                expected = None
        if expected is not None:
            # Studio switches its subprocess separately. Comparison sessions
            # live in this process and can still belong to the previous EP.
            engine = normalize_swap_model(SWAP_PRESETS[self.goal][0])
            arc = "facedancer_arcface" if engine == "facedancer" else "arcface"
            required = {engine, arc, "fan68", "bisenet", "xseg"}
            if self.enhance:
                required.add("gfpgan")
            stale = {
                name for name, chain in active_session_providers().items()
                if name in required and (not chain or chain[0] != expected)
            }
            if stale:
                unload_swap_sessions(only=stale)
        self.swapper, _ = build_swapper(self.goal, allow_fallback=False)
        embedding, _ = self.swapper.source_identity(image)
        self.source = {"embedding": embedding}
        self.engine = self.swapper.model
        if not self.single:
            return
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
            if self.single:
                output, meta = self.swapper.swap_realtime(
                    target, self.source, quality="fast", boost=1
                )
            else:
                output, meta = self.swapper.swap(
                    target,
                    self.source,
                    boost=1,
                    nonrigid_align=False,
                    sharpen=True,
                    preserve_glasses=self.preserve_glasses,
                    enhance=self.enhance,
                    color_alpha_override=0.96,
                    alignment_gate=True,
                    neck_taper=2.5,
                    boundary_detail=0.5,
                    enhance_blend=0.45,
                )
        except ValueError:
            return None
        if (
            not isinstance(output, np.ndarray)
            or not meta.get("mask_area_frac")
            or np.array_equal(output, target)
        ):
            return None
        if not self.single:
            from imageguard.evaluation.neural_swap import (
                active_session_providers,
                provider_label,
            )

            # Only trust the selected generator, even if another GPU session is warm.
            chain = active_session_providers().get(self.engine) or []
            if self.provider == "cuda" and (not chain or chain[0] != "CUDAExecutionProvider"):
                raise ComparisonError("Chưa xác nhận được CUDA cho mô hình ghép mặt")
            if self.engine == "inswapper" and not meta.get("semantic_mask"):
                raise ComparisonError("Thiếu vùng tách mặt · Kiểm tra BiSeNet và mốc mặt")
            ep = provider_label({self.engine: chain}, self.engine) or "Chưa rõ EP"
            return ModelFrame(target, output, f"{self.engine} · {ep}")
        fc = meta.get("face_crop")
        cm = meta.get("crop_mat")
        cmask = meta.get("crop_mask")
        if fc is not None and cm is not None and cmask is not None:
            self._crop_meta = (id(output), fc, cm, cmask)
        else:
            self._crop_meta = None
        return output, np.asarray(meta["landmarks"], dtype=np.float32)

    def render(self, target: np.ndarray, texture) -> np.ndarray | None:
        if not self.single:
            if isinstance(texture, ModelFrame) and texture.original is target:
                return texture.output
            return None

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
