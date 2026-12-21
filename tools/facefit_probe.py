"""In-memory sampling in a single isolated, offscreen Studio replay process."""
from __future__ import annotations

import os
import sys
import threading
from collections import deque
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import cv2
import numpy as np

from src.imageguard.evaluation.facefit_3d_metrics import (
    JACOBIAN_VISIBILITY_THRESHOLD,
    jacobian_fold_audit,
)


@dataclass
class Sample:
    index: int
    raw: np.ndarray
    output: np.ndarray | None = None
    uv: tuple[np.ndarray, np.ndarray] | None = None
    grid_alpha: np.ndarray | None = None
    alpha: np.ndarray | None = None
    occluded: np.ndarray | None = None
    grid_origin: tuple[int, int, float] | None = None

    def warp_audit(self):
        if self.uv is None or self.grid_alpha is None:
            return None
        if any(grid.shape != self.grid_alpha.shape for grid in self.uv):
            return None
        # Compare at the precision of the renderer. Promoting float32(0.05)
        # before comparing to a double would count the boundary as visible.
        visible = np.isfinite(self.grid_alpha) & (self.grid_alpha > JACOBIAN_VISIBILITY_THRESHOLD)
        if self.occluded is not None and self.grid_origin:
            x, y, scale = self.grid_origin
            to_camera = np.float32([
                [1 / scale, 0, (x + 0.5) / scale - 0.5],
                [0, 1 / scale, (y + 0.5) / scale - 0.5],
            ])
            covered = cv2.warpAffine(self.occluded.astype(np.uint8), to_camera, visible.shape[::-1],
                                     flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST)
            visible &= covered == 0
        return jacobian_fold_audit(*self.uv, visible)


def _worker_memory(pid):
    """Sample Windows dedicated GPU memory of this model worker only."""
    import win32pdh as pdh

    instances = pdh.EnumObjectItems(None, None, "GPU Process Memory", pdh.PERF_DETAIL_WIZARD)[1]
    query = pdh.OpenQuery()
    try:
        counters = [
            pdh.AddCounter(query, rf"\GPU Process Memory({name})\Dedicated Usage")
            for name in instances if name.startswith(f"pid_{pid}_")
        ]
        if counters:
            pdh.CollectQueryData(query)
            return sum(pdh.GetFormattedCounterValue(c, pdh.PDH_FMT_LARGE)[1] for c in counters) / 2**20
    finally:
        pdh.CloseQuery(query)
    return None


class Probe:
    """Join a composition to its first displayed pixels, never by index alone."""

    def __init__(self, stride: int = 6):
        self.stride = stride
        self.samples: list[Sample] = []
        self.vram: list[float] = []
        self._pending: deque[Sample] = deque(maxlen=6)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._watcher = None
        self._hooks = ExitStack()
        self.active = None

    def watch(self, worker):
        from imageguard.ui.widgets import live_demo_dialog as live

        preserve = live.preserve_hand

        def after_compose(raw, output, hand):
            count = preserve(raw, output, hand)
            if count:
                with self._lock:
                    for sample in reversed(self._pending):
                        if sample.raw is raw and sample.output is output:
                            if sample.occluded is None:
                                sample.occluded = np.zeros(raw.shape[:2], bool)
                            sample.occluded[hand.area] |= hand.opacity > 0.5
                            break
            return count

        # The render worker restores fresh and cached hands after composition.
        self._hooks.enter_context(patch.object(live, "preserve_hand", after_compose))

        def monitor():
            try:
                import pywintypes
            except ImportError:
                return
            while not self._stop.wait(0.5):
                pid = getattr(getattr(worker, "_process", None), "pid", None)
                if pid:
                    try:
                        value = _worker_memory(pid)
                    except (ImportError, OSError, pywintypes.error):
                        # PDH is optional and may be absent or localized.
                        return
                    if value is not None:
                        self.vram.append(value)

        if sys.platform == "win32":
            self._watcher = threading.Thread(target=monitor, daemon=True)
            self._watcher.start()

    def close(self):
        self._hooks.close()
        self._stop.set()
        if self._watcher:
            self._watcher.join(timeout=2)
        self._pending.clear()

    def texture(self, serial, frame, meta):
        pass

    @contextmanager
    def observe(self, index, seq, frame, det, mesh, **kwargs):
        from imageguard.evaluation import tracker_compositor as tc

        with self._lock:
            skip = bool(self.samples and index < self.samples[-1].index + self.stride)
        if skip:
            yield
            return
        owner = threading.get_ident()
        sample = Sample(index, frame)
        self.active = sample
        expand = tc._expand_face_layer
        layers = tc._apply_layers
        rim = None

        def capture_rims(alpha, masks):
            nonlocal rim
            if threading.get_ident() == owner and masks and not masks[0].obstructed:
                rim = np.ones_like(alpha)
                layers(rim, masks)
            return layers(alpha, masks)

        def capture_expand(face, alpha, x, y, scale, *args, **kw):
            nonlocal rim
            if threading.get_ident() == owner:
                sample.grid_origin = (x, y, scale)
                sample.grid_alpha = alpha.copy()
                if rim is not None:
                    _, rim, _ = expand(face, rim, x, y, scale, *args, **kw)
            return expand(face, alpha, x, y, scale, *args, **kw)

        def wrap_blend(original):
            def blend(donor, camera, alpha, *args, **kw):
                if threading.get_ident() == owner and np.shares_memory(camera, frame):
                    top, offset = divmod(camera.ctypes.data - frame.ctypes.data, frame.strides[0])
                    left = offset // frame.strides[1]
                    h, w = alpha.shape
                    region = np.s_[top:top+h, left:left+w]
                    sample.alpha = np.zeros(frame.shape[:2], np.float32)
                    sample.alpha[region] = alpha
                    if sample.grid_alpha is None:
                        sample.grid_origin = (left, top, 1.0)
                        sample.grid_alpha = alpha.copy()
                    if rim is not None and rim.shape == alpha.shape:
                        sample.occluded = np.zeros(frame.shape[:2], bool)
                        sample.occluded[region] = rim < 0.5
                return original(donor, camera, alpha, *args, **kw)
            return blend

        class LocalCV:
            def __getattr__(self, name):
                return getattr(cv2, name)

            blendLinear = staticmethod(wrap_blend(cv2.blendLinear))

            @staticmethod
            def remap(src, x, y, interpolation, *args, **kw):
                if (threading.get_ident() == owner and interpolation == cv2.INTER_CUBIC
                        and src.ndim == 3 and src.shape[2] == 3):
                    sample.uv = (x[..., 0], x[..., 1]) if y is None else (x, y)
                return cv2.remap(src, x, y, interpolation, *args, **kw)

        try:
            with ExitStack() as stack:
                stack.enter_context(patch.object(tc, "cv2", LocalCV()))
                stack.enter_context(patch.object(tc, "_apply_layers", capture_rims))
                stack.enter_context(patch.object(tc, "_expand_face_layer", capture_expand))
                if os.environ.get("IMAGEGUARD_LIVE_3D_PIPELINE") == "v2":
                    from imageguard.evaluation import face_renderer_3d as renderer
                    stack.enter_context(patch.object(renderer, "fast_two_band_blend_roi",
                                                     wrap_blend(renderer.fast_two_band_blend_roi)))
                yield
        finally:
            self.active = None

    def finish(self, result):
        if self.active is not None and result[0][2]:
            self.active.output = result[0][0]
            if not result[1].get("rim_only"):
                self.active.occluded = None
            with self._lock:
                self._pending.append(self.active)

    def publish(self, index, output, latency_ms):
        with self._lock:
            if self.samples and index < self.samples[-1].index + self.stride:
                return
            for sample in self._pending:
                if sample.index == index and sample.output is output:
                    self.samples.append(sample)
                    break
