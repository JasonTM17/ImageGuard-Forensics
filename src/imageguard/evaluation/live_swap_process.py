"""Keep live model loading and inference out of the desktop interpreter."""

from __future__ import annotations

import atexit
import contextlib
import multiprocessing as mp
import os
import pickle
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from imageguard.evaluation.face_mesh import FaceDetection
from imageguard.evaluation.live_metric_pose import LiveMetricPose
from imageguard.evaluation.shm_transport import (
    DEFAULT_INPUT_SHAPE,
    FLAG_FIELDS,
    LiveSharedArena,
    ShmHeader,
    is_shm_control,
    pack_control,
    pack_header,
    shm_transport_enabled,
    unpack_control,
    unpack_header,
)

_REQUEST_TIMEOUT_S = 15.0
_MODEL_PREPARE_TIMEOUT_S = 45.0
_TRT_COMPILE_TIMEOUT_S = 600.0
_HEARTBEAT_INTERVAL_S = 2.0
_SHM_EXTRA_LIMIT_BYTES = 64 * 1024
_SHM_REQUEST_TAG = "__ig_shm_req_v1__"
_SHM_RETRY_KEY = "__ig_shm_retry_v1__"
_DIRECT_FRAME = (720, 1280, 3)
_DIRECT_BOUNDS = (0, 0, *_DIRECT_FRAME[:2])
_TRT_PROVIDER_CHOICES = frozenset({"tensorrt", "trt"})
_TRT_COMPILE_DONE_REQUESTS = frozenset(
    {"precompile_tensorrt", "swap_realtime", "swap_realtime_roi", "swap_full"}
)


@dataclass(frozen=True, slots=True)
class _CropClock:
    """Capture time for YuNet residual filtering. Metric crops bypass that filter."""

    captured_at: float


class LiveModelProcessError(RuntimeError):
    """The process cannot safely serve further frames in this generation."""


def _source_key(path: Path) -> tuple[Path, int, int]:
    resolved = path.resolve()
    stat = resolved.stat()
    return resolved, stat.st_mtime_ns, stat.st_size


def _read_donor(path: Path) -> np.ndarray:
    bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Không giải mã được tệp ảnh mặt nguồn.")
    return bgr


_DONOR_BANK_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})


def _donor_bank_files(path: Path) -> list[Path]:
    if not path.is_dir():
        return [path]
    return sorted(
        (
            item
            for item in path.iterdir()
            if item.is_file() and item.suffix.lower() in _DONOR_BANK_SUFFIXES
        ),
        key=lambda item: item.name.lower(),
    )


def _load_donor_bank(path: Path) -> Any:
    from imageguard.evaluation.donor_bank import (
        DonorLatentBank,
        resolve_view_synthesizer,
    )

    synth = resolve_view_synthesizer(os.environ.get("IMAGEGUARD_DONOR_VIEW_SYNTH"))
    return DonorLatentBank(path, view_synthesizer=synth)


@dataclass(frozen=True, slots=True)
class _LiveTransport:
    compact_crop_reply: bool = True
    compact_frame_request: bool = True

    @classmethod
    def from_environment(cls) -> _LiveTransport:
        return cls(
            compact_crop_reply=os.environ.get("IMAGEGUARD_LIVE_COMPACT_CROP", "1") == "1",
            compact_frame_request=os.environ.get("IMAGEGUARD_LIVE_COMPACT_INPUT", "1") == "1",
        )


def _compact_frame_roi(
    frame: np.ndarray,
    face_detection: Any,
    mesh_landmarks: np.ndarray | None = None,
    *,
    metric_pose: LiveMetricPose | None = None,
    model: str = "hyperswap",
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Cắt vùng mặt đủ rộng quanh mốc để giảm băng thông IPC cho ``crop_only=True``.

    Với tư thế 3D, lấy cả bốn góc chiếu ngược và biên nội suy. Khoảng cách
    hai mắt trên ảnh co lại khi quay đầu nên riêng nó không đủ để tính vùng cắt.
    """
    if (
        not isinstance(frame, np.ndarray)
        or frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
        or face_detection is None
    ):
        return None
    try:
        bbox, _conf, raw_pts = face_detection
        pts = np.asarray(raw_pts, dtype=np.float64).reshape(5, 2)
        bx, by, bw, bh = (float(v) for v in bbox)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(pts).all() or bw <= 0.0 or bh <= 0.0:
        return None
    eye_span = float(np.linalg.norm(pts[1] - pts[0]))
    if not np.isfinite(eye_span) or eye_span < 8.0:
        return None
    cx = float((pts[0, 0] + pts[1, 0]) * 0.5)
    cy = float((pts[0, 1] + pts[1, 1]) * 0.5)
    radius = max(2.85 * eye_span + 32.0, max(bw, bh) * 0.95 + 32.0)
    min_x = min(cx - radius, bx - 16.0, float(pts[:, 0].min()) - 16.0)
    max_x = max(cx + radius, bx + bw + 16.0, float(pts[:, 0].max()) + 16.0)
    min_y = min(cy - radius, by - 16.0, float(pts[:, 1].min()) - 16.0)
    max_y = max(cy + radius, by + bh + 16.0, float(pts[:, 1].max()) + 16.0)
    if (
        isinstance(mesh_landmarks, np.ndarray)
        and mesh_landmarks.ndim == 2
        and mesh_landmarks.shape[1] == 2
        and mesh_landmarks.size > 0
        and np.isfinite(mesh_landmarks).all()
    ):
        min_x = min(min_x, float(mesh_landmarks[:, 0].min()) - 16.0)
        max_x = max(max_x, float(mesh_landmarks[:, 0].max()) + 16.0)
        min_y = min(min_y, float(mesh_landmarks[:, 1].min()) - 16.0)
        max_y = max(max_y, float(mesh_landmarks[:, 1].max()) + 16.0)
    h, w = int(frame.shape[0]), int(frame.shape[1])
    if metric_pose is not None:
        from imageguard.evaluation.neural_swap import (
            _generator_template,
            normalize_swap_model,
        )

        # The live worker uses boost=1. Use its exact transform including roll.
        size = 128 if normalize_swap_model(model) == "inswapper" else 256
        crop = metric_pose.crop(pts, _generator_template(model, 1), size, frame.shape)
        if crop is not None:
            inv = cv2.invertAffineTransform(crop[0].astype(np.float64))
            s = size - 1
            corners = np.array([[0, 0, 1], [s, 0, 1], [0, s, 1], [s, s, 1]]) @ inv.T
            left, top = corners.min(axis=0) - 3
            right, bottom = corners.max(axis=0) + 3
            # BORDER_REFLECT_101 can read back into the image from outside
            # the crop. Transmit the full input for such edge cases.
            if left < 0 or top < 0 or right >= w or bottom >= h:
                return None
            min_x, min_y = min(min_x, left), min(min_y, top)
            max_x, max_y = max(max_x, right), max(max_y, bottom)
    x0 = max(0, int(np.floor(min_x)))
    y0 = max(0, int(np.floor(min_y)))
    x1 = min(w, int(np.ceil(max_x)))
    y1 = min(h, int(np.ceil(max_y)))
    if x1 <= x0 or y1 <= y0:
        return None
    if (x1 - x0) * (y1 - y0) > int(0.85 * h * w):
        return None
    # write_request accepts a strided view. The synchronous call owns the
    # frame until it is copied into its slot (or serialized on fallback).
    return frame[y0:y1, x0:x1], (x0, y0, h, w)


def _encode_shm_reply(
    arena: LiveSharedArena, request_header: ShmHeader, value: Any,
) -> bytes | None:
    """Keep the full-resolution fit field and glasses together in one slot."""
    try:
        if not (isinstance(value, tuple) and len(value) == 2):
            return None
        result, meta = value
        if not isinstance(meta, dict):
            return None
        crop = meta.get("face_crop")
        crop_mask = meta.get("crop_mask")
        if not isinstance(crop, np.ndarray) or not isinstance(crop_mask, np.ndarray):
            return None
        if result is not crop or meta.get("maskf") is not None:
            return None
        slim = dict(meta)
        del slim["face_crop"], slim["crop_mask"]
        geom = slim.get("generated_mesh")
        offsets = slim.get("crop_fit_offsets")
        if geom is not None:
            if not isinstance(geom, np.ndarray):
                return None
            del slim["generated_mesh"]
        if offsets is not None:
            if not isinstance(offsets, np.ndarray):
                return None
            del slim["crop_fit_offsets"]
        header = arena.write_reply(
            request_header, crop=crop, crop_mask=crop_mask, geom=geom,
            aux=offsets, aux_kind=1 if offsets is not None else 0,
        )
        arena.write_fields(header, slim)
        return pack_header(header)
    except (ValueError, TypeError, RuntimeError, OSError, MemoryError, OverflowError):
        # Instrumented, non-compact or unsupported values retain the original
        # pickle path. Never retry inference just because a result did not fit.
        return None


def _decode_shm_reply(
    arena: LiveSharedArena, request_header: ShmHeader, envelope: bytes,
) -> tuple[np.ndarray, dict[str, Any]]:
    reply_header = unpack_header(envelope)
    if reply_header.seq != request_header.seq or reply_header.slot != request_header.slot:
        raise ValueError("SharedMemory reply lệch slot/seq với request.")
    reply = arena.read_reply(reply_header)
    meta = arena.read_fields(reply_header)
    meta["face_crop"] = reply.crop
    meta["crop_mask"] = reply.crop_mask
    if reply.geom is not None:
        meta["generated_mesh"] = reply.geom
    if reply.aux is not None:
        meta["crop_fit_offsets"] = reply.aux
    return reply.crop, meta


class _LiveModels:
    """Native objects stay in the child, including masks and landmark state."""

    def __init__(self) -> None:
        self._fast_cache: dict[tuple[Path, int, int, str, bool, bool], Any] = {}
        self._fast: Any = None
        self._fast_generation: int | None = None
        self._selection: tuple[str, str, bool] | None = None
        self._full_key: tuple[Path, int, int, str] | None = None
        self._full_source: dict[str, Any] | None = None
        self._full: Any = None
        self._filter: Any = None
        self._generation: int | None = None
        self._transport = _LiveTransport.from_environment()
        self._hyper_primed = False
        self._roi_canvas: np.ndarray | None = None
        self._shared_generated_mesh: Any = None

    def _select_model(self, mode: str, name: str, restore: bool = False) -> None:
        """Retire the previous generator before allocating a different one.

        Calls are serialized in the model child. Keep the same-model donor
        cache and the shared tracker warm when only the portrait changes.
        """
        selection = mode, name, restore
        if self._selection == selection:
            return
        from imageguard.evaluation.neural_swap import unload_swap_sessions

        if self._selection is not None:
            self._clear_sources()
        # Full presets may resolve to a fallback. Never retain a generator
        # based on a requested preset label alone.
        keep = {name} if mode == "fast" else set()
        if "hyperswap" not in keep:
            self._hyper_primed = False
        unload_swap_sessions(keep=keep)
        self._selection = selection

    def _ensure_generated_mesh(self) -> Any:
        if self._shared_generated_mesh is None:
            with contextlib.suppress(Exception):
                from imageguard.evaluation.face_mesh import FaceMeshTracker

                self._shared_generated_mesh = FaceMeshTracker(still=True)
        return self._shared_generated_mesh

    def warmup_hyperswap(
        self, weights_only: bool = False, donor_path: Path | None = None
    ) -> dict[str, Any]:
        from imageguard.evaluation.neural_swap import (
            NeuralFaceSwapper,
            active_session_providers,
        )

        t0 = time.perf_counter()
        if weights_only:
            # Leave kernel priming for the overlap with tracker creation.
            try:
                NeuralFaceSwapper(model="hyperswap", load_arcface=False)
            except TypeError:
                NeuralFaceSwapper(model="hyperswap")
            return {
                "providers": active_session_providers(),
                "warm_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "weights_only": True,
                "donor_prepared": False,
            }
        donor_prepared = False
        if donor_path is not None and Path(donor_path).is_file():
            self.prepare_realtime(Path(donor_path), "hyperswap", False, generation=0)
            donor_prepared = True
        else:
            try:
                NeuralFaceSwapper(model="hyperswap", load_arcface=False)
            except TypeError:
                NeuralFaceSwapper(model="hyperswap")
            prefetch = self._start_kernel_prefetch()
            try:
                self._ensure_generated_mesh()
            finally:
                if prefetch is not None:
                    prefetch.join()
            if not self._hyper_primed:
                _prime_hyper_kernel()
                self._hyper_primed = True
        return {
            "providers": active_session_providers(),
            "warm_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "weights_only": False,
            "donor_prepared": donor_prepared,
        }

    def _start_kernel_prefetch(self) -> threading.Thread | None:
        """Prime only a loaded CUDA session, once per serial model worker."""
        if self._hyper_primed or os.getenv("IMAGEGUARD_LIVE_KERNEL_PREFETCH", "1") != "1":
            return None
        from imageguard.evaluation.neural_swap import (
            active_session_providers,
            live_graph_active,
        )

        active_ep = active_session_providers().get("hyperswap", [])[:1]
        if active_ep not in (["CUDAExecutionProvider"], ["TensorrtExecutionProvider"]):
            return None
        if live_graph_active():
            # Capture and replay on the same serial model thread. The regular
            # CUDA session can still prefetch while the tracker is constructed.
            _prime_hyper_kernel()
            self._hyper_primed = True
            return None
        self._hyper_primed = True

        def prime() -> None:
            # Optional. A real inference will still report any model failure.
            with contextlib.suppress(Exception):
                _prime_hyper_kernel()

        worker = threading.Thread(target=prime, name="LiveKernelPrefetch", daemon=True)
        try:
            worker.start()
        except RuntimeError:
            return None
        return worker

    def prepare_realtime(
        self, path: Path, model: str, restore: bool, generation: int = 0,
    ) -> None:
        from imageguard.evaluation.neural_swap import (
            live_graph_active,
            load_cached_donor_embedding,
            save_cached_donor_embedding,
        )
        from imageguard.evaluation.realtime_swap import RealtimeFaceSwapper

        is_bank = path.is_dir()
        key = (*_source_key(path), model, restore, is_bank)
        self._select_model("fast", model, restore)
        swapper = self._fast_cache.get(key)
        if swapper is None:
            if len(self._fast_cache) >= 4:
                oldest = self._fast_cache.pop(next(iter(self._fast_cache)))
                # Giữ nguyên shared FaceMeshTracker(still=True) giữa các ảnh nguồn.
                if getattr(oldest, "_generated_mesh", None) is self._shared_generated_mesh:
                    oldest._generated_mesh = None
                with contextlib.suppress(Exception):
                    oldest.close()
            donor_bank = None
            if is_bank:
                try:
                    donor_bank = _load_donor_bank(path)
                    files = _donor_bank_files(path)
                    if not files:
                        raise ValueError("Thư mục ảnh nguồn rỗng")
                    donor_img = _read_donor(files[0])
                except Exception as exc:
                    raise RuntimeError(
                        f"Không nạp được ngân hàng ảnh nguồn: {type(exc).__name__}: {exc}"
                    ) from exc
                cached_emb = None
            else:
                cached_emb = load_cached_donor_embedding(key[0], model)
                need_donor_img = (
                    cached_emb is None
                    or (
                        os.environ.get("IMAGEGUARD_LIVE_DONOR_DETAIL", "1") == "1"
                        and key[0].is_file()
                    )
                )
                donor_img = np.zeros((1, 1, 3), dtype=np.uint8)
                if need_donor_img:
                    try:
                        donor_img = _read_donor(key[0])
                    except Exception:
                        if cached_emb is None:
                            raise
                        donor_img = np.zeros((1, 1, 3), dtype=np.uint8)
            swapper = RealtimeFaceSwapper(
                donor_img,
                model=model,
                boost=1,
                mask_every=10,
                jump_frac=0.22,
                use_xseg=True,
                use_laplacian=True,
                detect_max_side=480,
                async_mask=True,
                restore=restore,
                restore_every=3,
                live_detail_restore=True,
                max_reproj_px=5.5,
                prefer_model_mask=(model == "hyperswap"),
                source_embedding=cached_emb,
                compact_gate=self._transport.compact_crop_reply,
                donor_bank=donor_bank,
            )
            if (not is_bank and cached_emb is None
                    and getattr(swapper, "_embedding", None) is not None
                    and getattr(swapper, "_cacheable_embedding", True)):
                save_cached_donor_embedding(key[0], model, swapper._embedding)
            # Keep tracker creation on its owner thread. Never let a dummy
            # inference compete with a real frame or touch the temporal state.
            prefetch = None
            # Capture the CUDA graph on the model thread under the load
            # deadline. Local restoration uses the same generator and crop.
            if model == "hyperswap" and (not restore or live_graph_active()):
                prefetch = self._start_kernel_prefetch()
            try:
                swapper._generated_mesh = self._ensure_generated_mesh()
            finally:
                if prefetch is not None:
                    prefetch.join()
            self._fast_cache[key] = swapper
        elif self._fast_generation != generation or self._fast is not swapper:
            # Reuse loaded weights, but never the previous session's mask or pose.
            swapper.reset()
        self._fast_generation = generation
        self._fast = swapper

    def swap_realtime(
        self, frame: np.ndarray, crop_only: bool, mesh: np.ndarray | None, detection: Any,
        metric_pose: LiveMetricPose | _CropClock | None = None,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        fit_args: dict[str, Any] = {}
        if isinstance(metric_pose, _CropClock):
            fit_args["captured_at"] = metric_pose.captured_at
        elif metric_pose is not None:
            fit_args["metric_pose"] = metric_pose
            if isinstance(metric_pose, LiveMetricPose) and metric_pose.captured_at is not None:
                fit_args["captured_at"] = metric_pose.captured_at
        result, meta = self._fast.swap(
            frame, crop_only=crop_only, mesh_landmarks=mesh, face_detection=detection,
            **fit_args,
        )
        if result is not None and meta.get("engine_effective") == "hyperswap":
            from imageguard.evaluation.neural_swap import live_graph_active

            meta["cuda_graph"] = live_graph_active()
        if crop_only and self._transport.compact_crop_reply and result is not None and meta.get("crop_only") is True:
            crop = meta.get("face_crop")
            matrix = meta.get("crop_mat")
            crop_mask = meta.get("crop_mask")
            if (
                isinstance(crop, np.ndarray) and crop.dtype == np.uint8
                and crop.ndim == 3 and crop.shape[2] == 3 and crop.size > 0
                and isinstance(matrix, np.ndarray) and matrix.shape == (2, 3)
                and np.issubdtype(matrix.dtype, np.floating) and np.isfinite(matrix).all()
                and isinstance(crop_mask, np.ndarray) and crop_mask.shape == crop.shape[:2]
            ):
                # The renderer uses the crop mask. The worker keeps the
                # projected mask locally for the next frame's occlusion gate.
                meta = {**meta, "maskf": None}
        return result, meta

    def swap_realtime_roi(
        self,
        roi: np.ndarray,
        bounds: tuple[int, int, int, int],
        crop_only: bool,
        mesh: np.ndarray | None,
        detection: Any,
        metric_pose: LiveMetricPose | _CropClock | None = None,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        x0, y0, h, w = bounds
        if x0 == y0 == 0 and roi.shape == (h, w, 3):
            return self.swap_realtime(roi, crop_only, mesh, detection, metric_pose)
        if self._roi_canvas is None or self._roi_canvas.shape != (h, w, 3):
            self._roi_canvas = np.zeros((h, w, 3), dtype=np.uint8)
        rh, rw = int(roi.shape[0]), int(roi.shape[1])
        self._roi_canvas[y0 : y0 + rh, x0 : x0 + rw] = roi
        return self.swap_realtime(self._roi_canvas, crop_only, mesh, detection, metric_pose)

    def prepare_full(self, path: Path, goal: str, generation: int) -> None:
        from imageguard.evaluation.neural_swap import OneEuroLandmarkFilter
        from imageguard.evaluation.swap_goals import build_swapper

        key = (*_source_key(path), goal)
        self._select_model("full", goal)
        swapper = self._full
        if swapper is None:
            swapper, _ = build_swapper(goal, allow_fallback=True)
        if self._full_key != key:
            self._full_source = swapper.prepare_source(_read_donor(key[0]))
            self._full_key = key
        if self._generation != generation:
            self._filter = OneEuroLandmarkFilter(fps=12.0)
            self._generation = generation
        self._full = swapper

    def swap_full(
        self, frame: np.ndarray, face_detection: FaceDetection | None = None,
        restore: bool = False,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        return self._full.swap(
            frame, self._full_source, boost=1, landmark_filter=self._filter,
            face_detection=face_detection, nonrigid_align=False, sharpen=restore,
        )

    def precompile_tensorrt(self, donor_path: Path | None = None) -> dict[str, Any]:
        """Warm the HyperSwap session/engine before live capture needs it."""
        from imageguard.evaluation.neural_swap import (
            NeuralFaceSwapper,
            active_session_providers,
            hyperswap_path,
        )
        from imageguard.forensics.ml.ort_runtime import (
            tensorrt_cache_dir,
            tensorrt_model_cache_dir,
        )

        t0 = time.perf_counter()
        donor_prepared = False
        if donor_path is not None and Path(donor_path).is_file():
            self.prepare_realtime(Path(donor_path), "hyperswap", False, generation=0)
            donor_prepared = True
        else:
            try:
                NeuralFaceSwapper(model="hyperswap", load_arcface=False)
            except TypeError:
                NeuralFaceSwapper(model="hyperswap")
            if not self._hyper_primed:
                _prime_hyper_kernel()
                self._hyper_primed = True
        providers = active_session_providers()
        trt_active = providers.get("hyperswap", [])[:1] == ["TensorrtExecutionProvider"]
        cache_dir = tensorrt_model_cache_dir(hyperswap_path()) if trt_active else tensorrt_cache_dir()
        cached_files: list[str] = []
        if cache_dir is not None:
            with contextlib.suppress(OSError):
                cached_files = sorted(p.name for p in cache_dir.iterdir() if p.is_file())
        return {
            "providers": providers,
            "warm_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "donor_prepared": donor_prepared,
            "tensorrt_cache_dir": str(cache_dir) if cache_dir is not None else None,
            "tensorrt_cache_active": trt_active and cache_dir is not None,
            "tensorrt_cache_files": cached_files,
        }

    def _clear_sources(self) -> None:
        for swapper in self._fast_cache.values():
            if getattr(swapper, "_generated_mesh", None) is self._shared_generated_mesh:
                swapper._generated_mesh = None
            with contextlib.suppress(Exception):
                swapper.close()
        self._fast_cache.clear()
        self._fast = None
        self._fast_generation = None
        if self._full is not None:
            with contextlib.suppress(Exception):
                close_full = getattr(self._full, "close", None)
                if callable(close_full):
                    close_full()
        self._full = self._full_key = self._full_source = None
        self._filter = self._generation = None

    def close(self) -> None:
        from imageguard.evaluation.neural_swap import unload_swap_sessions

        self._clear_sources()
        self._selection = None
        self._hyper_primed = False
        if self._shared_generated_mesh is not None:
            with contextlib.suppress(Exception):
                self._shared_generated_mesh.close()
            self._shared_generated_mesh = None
        self._roi_canvas = None
        unload_swap_sessions()


def _prime_hyper_kernel() -> None:
    from imageguard.evaluation.neural_swap import _hyper_session, _run_hyperswap

    latent = np.zeros(512, np.float32)
    latent[0] = 1.0
    _run_hyperswap(_hyper_session(), latent, np.zeros((256, 256, 3), np.uint8))


def _warmup_hyperswap() -> None:
    """Prepare only weights and kernels. Never read a camera or a donor here."""
    from imageguard.evaluation.neural_swap import NeuralFaceSwapper

    NeuralFaceSwapper(model="hyperswap")
    _prime_hyper_kernel()
    # Load the landmark runtime in the child. The actual tracker belongs to
    # the selected source and is still constructed by prepare_realtime.
    import importlib

    importlib.import_module("mediapipe")


def _change_live_priority(expected: int, target: int) -> bool:
    """Change only the current process, without overriding a custom priority."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    try:
        # The pseudo-handle is pointer-sized. Default ctypes int conversion
        # loses its upper bits on 64-bit Windows (ERROR_INVALID_HANDLE).
        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.GetPriorityClass.argtypes = (wintypes.HANDLE,)
        kernel.GetPriorityClass.restype = wintypes.DWORD
        kernel.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.SetPriorityClass.restype = wintypes.BOOL
        process = kernel.GetCurrentProcess()
        return kernel.GetPriorityClass(process) == expected and bool(kernel.SetPriorityClass(process, target))
    except (AttributeError, OSError, ctypes.ArgumentError):
        return False


@contextlib.contextmanager
def live_process_priority() -> Iterator[None]:
    """Temporarily prefer live processing to other normal-priority work."""
    normal, above_normal = 0x20, 0x8000
    changed = _change_live_priority(normal, above_normal)
    try:
        yield
    finally:
        if changed:
            _change_live_priority(above_normal, normal)


def _serve(conn: Connection) -> None:
    from imageguard.evaluation.neural_swap import live_model_worker

    with contextlib.suppress(Exception):
        import cv2

        try:
            threads = int(os.environ.get("IMAGEGUARD_LIVE_CHILD_CV_THREADS", "2"))
        except ValueError:
            threads = 2
        cv2.setNumThreads(max(1, min(8, threads)))
    models = _LiveModels()
    handlers = {
        "warmup_hyperswap": models.warmup_hyperswap,
        "prepare_realtime": models.prepare_realtime,
        "prepare_full": models.prepare_full,
        "swap_realtime": models.swap_realtime,
        "swap_realtime_roi": models.swap_realtime_roi,
        "swap_full": models.swap_full,
        "precompile_tensorrt": models.precompile_tensorrt,
    }
    attached_arena: LiveSharedArena | None = None

    def _attached(name: str) -> LiveSharedArena:
        nonlocal attached_arena
        if attached_arena is not None and (
            attached_arena.name != name or attached_arena.closed
        ):
            with contextlib.suppress(Exception):
                attached_arena.close()
            attached_arena = None
        if attached_arena is None:
            attached_arena = LiveSharedArena.attach(name)
        return attached_arena

    try:
        with conn, live_model_worker(), live_process_priority():
            while True:
                wire = conn.recv_bytes()
                message = wire if is_shm_control(wire) else pickle.loads(wire)
                shm_request = isinstance(message, (bytes, bytearray))
                extra: Any = None
                if (
                    not shm_request
                    and isinstance(message, tuple)
                    and len(message) == 3
                    and message[0] == _SHM_REQUEST_TAG
                ):
                    shm_request = True
                if shm_request:
                    if isinstance(message, (bytes, bytearray)):
                        control_bytes = bytes(message)
                    else:
                        control_bytes = bytes(message[1])
                        extra = message[2]
                    try:
                        header, arena_name = unpack_control(control_bytes)
                    except Exception as exc:  # noqa: BLE001 - bad control frame
                        response = False, str(exc)
                    else:
                        try:
                            arena = _attached(arena_name)
                        except Exception:  # noqa: BLE001 - parent retries via Pipe
                            response = True, {_SHM_RETRY_KEY: True}
                        else:
                            try:
                                if header.flags & FLAG_FIELDS:
                                    fields = arena.read_fields(header)
                                    extra = (
                                        _CropClock(**fields) if fields.keys() == {"captured_at"}
                                        else LiveMetricPose(**fields)
                                    )
                                with arena.borrow_request(header) as request:
                                    # A generated-fit thread may outlive a failed mask pass.
                                    # Detach its small mesh before this slot can be recycled.
                                    call_args: list[Any] = [
                                        request.roi,
                                        request.bounds,
                                        header.crop_only,
                                        None if request.mesh_landmarks is None else request.mesh_landmarks.copy(),
                                        request.detection,
                                    ]
                                    if extra is not None:
                                        call_args.append(extra)
                                    try:
                                        value = handlers["swap_realtime_roi"](*call_args)
                                    finally:
                                        call_args.clear()
                                envelope = _encode_shm_reply(arena, header, value)
                            except Exception as exc:  # noqa: BLE001 - model error
                                response = False, str(exc)
                            else:
                                if envelope is not None:
                                    conn.send_bytes(envelope)
                                    continue
                                response = True, value
                else:
                    name, args = message
                    try:
                        value = handlers[name](*args)
                    except Exception as exc:  # noqa: BLE001 - return model errors to the dialog
                        response = False, str(exc)
                    else:
                        response = True, value
                conn.send_bytes(pickle.dumps(response, protocol=pickle.HIGHEST_PROTOCOL))
    except (EOFError, OSError):
        pass
    finally:
        if attached_arena is not None:
            with contextlib.suppress(Exception):
                attached_arena.close()
        models.close()


class LiveSwapProcess:
    """Serial requests from the live neural worker. Closing never joins on Qt."""

    def __init__(self) -> None:
        self._closed = threading.Event()
        self._io_lock = threading.Lock()
        self._process_lock = threading.Lock()
        self._process: BaseProcess | None = None
        self._deadline: float | None = None
        self._conn: Connection | None = None
        self._generation = -1
        self._failure = ""
        self._warmup_started = False
        self._transport = _LiveTransport.from_environment()
        self._realtime_model = "hyperswap"
        self._provider_choice = os.environ.get("IMAGEGUARD_SWAP_PROVIDER", "cpu").strip().lower()
        self._status_lock = threading.Lock()
        self._warm_state = "idle"
        self._warm_providers: dict[str, list[str]] = {}
        self._warm_ms = 0.0
        self._warm_error = ""
        self._warm_callbacks: list[Callable[[dict[str, Any]], None]] = []
        self._warm_stage = "idle"
        self._warm_progress = ""
        self._warm_started_at = 0.0
        self._warm_heartbeat_at = 0.0
        self._warm_heartbeat_count = 0
        self._warm_timeout_s = 0.0
        self._trt_compiled = False
        self._trt_request = ""
        self._trt_previous_ms = 0.0
        self._trt_target: str | None = None
        self._arena: LiveSharedArena | None = None
        self._shm_failed = False

    @property
    def warmup_started(self) -> bool:
        return self._warmup_started

    @property
    def provider_choice(self) -> str:
        return self._provider_choice

    def is_healthy(self) -> bool:
        return not self._closed.is_set() and not self._failure

    def is_busy(self) -> bool:
        with self._process_lock:
            return self._deadline is not None

    def _warm_snapshot_locked(self) -> dict[str, Any]:
        now = time.monotonic()
        elapsed_ms = 0.0
        if self._warm_started_at > 0.0:
            elapsed_ms = round(max(0.0, now - self._warm_started_at) * 1000.0, 1)
        return {
            "state": self._warm_state,
            "provider_choice": self._provider_choice,
            "providers": {k: list(v) for k, v in self._warm_providers.items()},
            "warm_ms": self._warm_ms,
            "error": self._warm_error,
            "stage": self._warm_stage,
            "progress": self._warm_progress,
            "elapsed_ms": elapsed_ms,
            "trt_request": self._trt_request,
            "startup_ms": self._trt_previous_ms + (elapsed_ms if self._trt_request else 0.0),
            "heartbeat_at": self._warm_heartbeat_at,
            "heartbeat_count": self._warm_heartbeat_count,
            "timeout_s": self._warm_timeout_s,
        }

    def warm_status(self) -> dict[str, Any]:
        with self._status_lock:
            return self._warm_snapshot_locked()

    def subscribe_warm_done(self, on_done: Callable[[dict[str, Any]], None]) -> None:
        """Nhận thông báo khi tiến trình nạp sẵn hoàn tất (gọi ngay nếu đã xong)."""
        snap: dict[str, Any] | None = None
        with self._status_lock:
            if self._warm_state in ("ready", "failed"):
                snap = self._warm_snapshot_locked()
            elif self._warm_state == "warming":
                self._warm_callbacks.append(on_done)
        if snap is not None:
            with contextlib.suppress(Exception):
                on_done(snap)

    def warmup_hyperswap(
        self,
        donor_path: Path | None = None,
        on_done: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """Nạp sẵn trọng số + kernel + FaceMesh (và donor mặc định nếu có) trên nền."""
        self._start_warmup(weights_only=False, donor_path=donor_path, on_done=on_done)

    def prefetch_weights(self) -> None:
        """Overlap session loading only with opening the capture device."""
        self._start_warmup(weights_only=True)

    def _start_warmup(
        self,
        *,
        weights_only: bool,
        donor_path: Path | None = None,
        on_done: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        if self._closed.is_set():
            return
        with self._status_lock:
            if self._warmup_started:
                if on_done is not None:
                    if self._warm_state in ("ready", "failed"):
                        snapshot = self._warm_snapshot_locked()
                    else:
                        self._warm_callbacks.append(on_done)
                        snapshot = None
                else:
                    snapshot = None
                already_started = True
            else:
                self._warmup_started = True
                self._warm_state = "warming"
                self._warm_stage = "warming"
                self._warm_error = ""
                self._warm_progress = ""
                self._warm_started_at = time.monotonic()
                self._warm_heartbeat_at = self._warm_started_at
                self._warm_heartbeat_count = 0
                self._warm_timeout_s = 0.0
                if on_done is not None:
                    self._warm_callbacks.append(on_done)
                snapshot = None
                already_started = False
        if already_started:
            if snapshot is not None and on_done is not None:
                with contextlib.suppress(Exception):
                    on_done(snapshot)
            return

        def load() -> None:
            result: Any = None
            err = ""
            try:
                if weights_only:
                    result = self._call("warmup_hyperswap", True)
                elif donor_path is not None:
                    result = self._call("warmup_hyperswap", False, donor_path)
                else:
                    result = self._call("warmup_hyperswap")
            except (RuntimeError, OSError) as exc:
                err = str(exc)
            callbacks: list[Callable[[dict[str, Any]], None]]
            with self._status_lock:
                if err:
                    self._warm_state = "failed"
                    self._warm_stage = "failed"
                    self._warm_error = err
                else:
                    self._warm_state = "ready"
                    self._warm_stage = "ready"
                    if isinstance(result, dict):
                        provs = result.get("providers")
                        if isinstance(provs, dict):
                            self._warm_providers = {str(k): list(v) for k, v in provs.items()}
                        ms_val = result.get("warm_ms")
                        if isinstance(ms_val, (int, float)):
                            self._warm_ms = float(ms_val)
                self._warm_progress = ""
                self._warm_timeout_s = 0.0
                self._warm_heartbeat_at = time.monotonic()
                snap = self._warm_snapshot_locked()
                callbacks = list(self._warm_callbacks)
                self._warm_callbacks.clear()
            for cb in callbacks:
                with contextlib.suppress(Exception):
                    cb(snap)

        try:
            threading.Thread(target=load, name="LiveModelWarmup", daemon=True).start()
        except RuntimeError:
            with self._status_lock:
                self._warmup_started = False
                self._warm_state = "idle"
                self._warm_stage = "idle"
                self._warm_callbacks.clear()

    def _note_trt_target(self, target: str) -> None:
        """A different generator needs its own TensorRT compile budget."""
        if target != self._trt_target:
            self._trt_target = target
            if self._uses_tensorrt_provider():
                self._trt_compiled = False

    def prepare_realtime(self, path: Path, model: str, restore: bool, generation: int) -> None:
        self._select_generation(generation)
        self._realtime_model = model
        self._note_trt_target(f"realtime:{str(model).strip().lower()}")
        self._call("prepare_realtime", path, model, restore, generation)

    def prepare_full(self, path: Path, goal: str, generation: int) -> None:
        self._select_generation(generation)
        self._note_trt_target(f"full:{str(goal).strip().lower()}")
        self._call("prepare_full", path, goal, generation)

    def swap(
        self, frame: np.ndarray, *, crop_only: bool,
        mesh_landmarks: np.ndarray | None = None, face_detection: Any = None,
        metric_pose: LiveMetricPose | None = None,
        captured_at: float | None = None,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        extra: tuple[LiveMetricPose | _CropClock, ...] = ()
        if mesh_landmarks is not None:
            if metric_pose is not None:
                if type(metric_pose) is LiveMetricPose and captured_at is not None:
                    # Keep the timestamp with its pose across both the shared
                    # frame path and a retry through the compact pipe.
                    metric_pose = replace(metric_pose, captured_at=captured_at)
                extra = (metric_pose,)
            elif crop_only and face_detection is not None and captured_at is not None:
                extra = (_CropClock(captured_at),)
        if (
            crop_only
            and self._transport.compact_frame_request
            and face_detection is not None
        ):
            # A 720p metric crop otherwise solves the same pose here and in
            # the child, then copies the ROI into a second full-size canvas.
            # With shared memory the worker can read the camera slot directly.
            if (
                extra and type(metric_pose) is LiveMetricPose
                and isinstance(frame, np.ndarray) and frame.shape == _DIRECT_FRAME
                and frame.dtype == np.uint8
                and not self._shm_failed and shm_transport_enabled()
            ):
                return self._call(
                    "swap_realtime_roi", frame, _DIRECT_BOUNDS,
                    True, mesh_landmarks, face_detection, metric_pose,
                )
            packed = _compact_frame_roi(
                frame, face_detection, mesh_landmarks,
                metric_pose=metric_pose if extra else None, model=self._realtime_model,
            )
            if packed is not None:
                roi, bounds = packed
                # With a clocked V1 crop covering half of a 720p frame,
                # copying into a slot and rebuilding the worker canvas
                # moves at least as many bytes as sending the frame once.
                if (
                    extra and type(extra[0]) is _CropClock and frame.shape == _DIRECT_FRAME
                    and roi.nbytes * 2 >= frame.nbytes
                    and not self._shm_failed and shm_transport_enabled()
                ):
                    roi, bounds = frame, _DIRECT_BOUNDS
                return self._call(
                    "swap_realtime_roi", roi, bounds, crop_only, mesh_landmarks, face_detection, *extra
                )
        return self._call("swap_realtime", frame, crop_only, mesh_landmarks, face_detection, *extra)

    def swap_full(
        self, frame: np.ndarray, face_detection: FaceDetection | None = None,
        restore: bool = False,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        if restore:
            return self._call("swap_full", frame, face_detection, True)
        return self._call("swap_full", frame, face_detection)

    def precompile_tensorrt_engines(self, donor_path: Path | None = None) -> dict[str, Any]:
        """Nạp/biên dịch trước engine HyperSwap (TRT dùng deadline biên dịch 600s)."""
        return self._call("precompile_tensorrt", donor_path)

    def _select_generation(self, generation: int) -> None:
        if generation != self._generation:
            self._generation = generation
            self._failure = ""

    def _uses_tensorrt_provider(self) -> bool:
        return str(self._provider_choice or "").strip().lower() in _TRT_PROVIDER_CHOICES

    def _request_timeout_s(self, name: str) -> float:
        if self._uses_tensorrt_provider() and not self._trt_compiled:
            return float(_TRT_COMPILE_TIMEOUT_S)
        # Opening a cold CUDA session and loading the donor can exceed the
        # per-frame deadline. Keep the original startup budget for model loads.
        # Startup prefetch opens the same cold CUDA session as prepare_realtime.
        # Killing it at the frame deadline forces capture to start over.
        if name == "warmup_hyperswap" and self._provider_choice in {"cuda", "auto"}:
            return _MODEL_PREPARE_TIMEOUT_S
        if name in {"prepare_realtime", "prepare_full"}:
            return _MODEL_PREPARE_TIMEOUT_S
        return float(_REQUEST_TIMEOUT_S)

    def _begin_trt_heartbeat(
        self, name: str, timeout_s: float,
    ) -> tuple[threading.Event, threading.Thread | None]:
        now = time.monotonic()
        with self._status_lock:
            self._warm_stage = "trt_compile"
            self._trt_request = name
            self._warm_progress = "Đang chuẩn bị TensorRT…"
            self._warm_started_at = now
            self._warm_heartbeat_at = now
            self._warm_heartbeat_count = 0
            self._warm_timeout_s = float(timeout_s)
        stop = threading.Event()

        def _beat() -> None:
            interval = max(0.01, float(_HEARTBEAT_INTERVAL_S))
            while not stop.wait(interval):
                with self._status_lock:
                    self._warm_heartbeat_at = time.monotonic()
                    self._warm_heartbeat_count += 1

        thread: threading.Thread | None = threading.Thread(
            target=_beat, name="LiveTrtHeartbeat", daemon=True,
        )
        try:
            thread.start()
        except RuntimeError:
            thread = None
        return stop, thread

    def _end_trt_heartbeat(
        self, handle: tuple[threading.Event, threading.Thread | None],
    ) -> None:
        stop, thread = handle
        stop.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=0.2)
        with self._status_lock:
            now = time.monotonic()
            # Sum active requests only. Exclude time spent waiting for a face.
            self._trt_previous_ms += round(max(0.0, now - self._warm_started_at) * 1000, 1)
            self._trt_request = ""
            self._warm_heartbeat_at = max(self._warm_heartbeat_at, now)
            if self._warm_state in ("ready", "failed"):
                self._warm_stage = self._warm_state
            elif self._warm_state == "warming":
                self._warm_stage = "warming"
            else:
                self._warm_stage = "idle"
            self._warm_progress = ""
            self._warm_timeout_s = 0.0

    def _close_arena(self) -> None:
        arena = self._arena
        self._arena = None
        if arena is not None:
            with contextlib.suppress(Exception):
                arena.close()

    def _ensure_arena(self, roi_shape: tuple[int, ...]) -> LiveSharedArena | None:
        if self._shm_failed or not shm_transport_enabled():
            return None
        try:
            rh, rw = int(roi_shape[0]), int(roi_shape[1])
        except (TypeError, ValueError, IndexError):
            return None
        if rh <= 0 or rw <= 0:
            return None
        arena = self._arena
        if arena is not None and not arena.closed:
            ah, aw = int(arena.input_shape[0]), int(arena.input_shape[1])
            if rh <= ah and rw <= aw:
                return arena
            # A turning face alternates between wide and tall crops. Keep
            # both maxima within a single HD allocation, including padding.
            # Do not combine unrelated oversized landscape/portrait inputs.
            if max(ah, rh) <= 768 and max(aw, rw) <= 1280:
                rh, rw = max(ah, rh), max(aw, rw)
            self._close_arena()
        elif arena is not None:
            self._close_arena()
        max_h = ((max(DEFAULT_INPUT_SHAPE[0], rh) + 63) // 64) * 64
        max_w = ((max(DEFAULT_INPUT_SHAPE[1], rw) + 63) // 64) * 64
        try:
            self._arena = LiveSharedArena.create(
                generation=max(0, int(self._generation)),
                input_shape=(max_h, max_w, 3),
            )
        except Exception:  # noqa: BLE001 - SharedMemory is an optional fast path
            self._shm_failed = True
            self._arena = None
            return None
        return self._arena

    def _prepare_shm_request(
        self, name: str, args: tuple[Any, ...],
    ) -> tuple[LiveSharedArena, bytes, ShmHeader, Any] | None:
        if name not in ("swap_realtime_roi", "swap_realtime") or not shm_transport_enabled() or self._shm_failed:
            return None
        if name == "swap_realtime":
            # Keep the full-frame RPC intact on Pipe fallback. Close-ups and
            # reflected crop edges can still use the arena with zero origin.
            if (len(args) not in (4, 5) or not args[1] or args[3] is None
                    or not self._transport.compact_frame_request):
                return None
            frame = args[0]
            if not isinstance(frame, np.ndarray) or frame.ndim != 3:
                return None
            args = (frame, (0, 0, *frame.shape[:2]), *args[1:])
        if len(args) not in (5, 6):
            return None
        roi, bounds, crop_only, mesh, detection = args[:5]
        extra = args[5] if len(args) == 6 else None
        if (
            not isinstance(roi, np.ndarray)
            or roi.ndim != 3
            or roi.shape[2] != 3
            or roi.dtype != np.uint8
        ):
            return None
        if extra is not None and type(extra) not in (LiveMetricPose, _CropClock):
            try:
                if len(pickle.dumps(extra, protocol=pickle.HIGHEST_PROTOCOL)) > _SHM_EXTRA_LIMIT_BYTES:
                    return None
            except Exception:  # noqa: BLE001 - fall back to Pipe for exotic extras
                return None
        arena = self._ensure_arena(tuple(int(v) for v in roi.shape))
        if arena is None:
            return None
        try:
            header = arena.write_request(
                roi,
                bounds,
                mesh_landmarks=mesh,
                crop_only=bool(crop_only),
                detection=detection,
            )
            if type(extra) is LiveMetricPose:
                fields: dict[str, Any] = {
                    "rotation": extra.rotation, "translation": extra.translation, "anchors": extra.anchors,
                }
                if extra.captured_at is not None:
                    fields["captured_at"] = extra.captured_at
                arena.write_fields(header, fields)
                header = replace(header, flags=header.flags | FLAG_FIELDS)
                extra = None
            elif type(extra) is _CropClock:
                arena.write_fields(header, {"captured_at": extra.captured_at})
                header = replace(header, flags=header.flags | FLAG_FIELDS)
                extra = None
            control = pack_control(header, arena.name)
        except (ValueError, TypeError, RuntimeError, OSError, MemoryError):
            return None
        return arena, control, header, extra

    def _pipe_roundtrip(
        self, conn: Connection, name: str, args: tuple[Any, ...],
    ) -> tuple[bool, Any]:
        # If either process cannot map the 720p slot, recover the original
        # compact Pipe request before serializing any camera pixels.
        if (
            name == "swap_realtime_roi" and len(args) == 6
            and type(args[5]) in (LiveMetricPose, _CropClock) and args[2] and args[3] is not None
            and args[1] == _DIRECT_BOUNDS
            and isinstance(args[0], np.ndarray) and args[0].shape == _DIRECT_FRAME
        ):
            frame, _, crop_only, mesh, detection, extra = args
            pose = extra if type(extra) is LiveMetricPose else None
            packed = _compact_frame_roi(
                frame, detection, mesh, metric_pose=pose, model=self._realtime_model,
            )
            if packed is None:
                name, args = "swap_realtime", (frame, crop_only, mesh, detection, extra)
            else:
                args = (*packed, crop_only, mesh, detection, extra)
        conn.send_bytes(pickle.dumps((name, args), protocol=pickle.HIGHEST_PROTOCOL))
        return pickle.loads(conn.recv_bytes())

    def _send_request_roundtrip(
        self, conn: Connection, name: str, args: tuple[Any, ...],
    ) -> tuple[bool, Any]:
        prepared = self._prepare_shm_request(name, args)
        if prepared is None:
            return self._pipe_roundtrip(conn, name, args)
        arena, control, header, extra = prepared
        wire = control if extra is None else pickle.dumps(
            (_SHM_REQUEST_TAG, control, extra), protocol=pickle.HIGHEST_PROTOCOL,
        )
        conn.send_bytes(wire)
        raw = conn.recv_bytes()
        if is_shm_control(raw):
            return True, _decode_shm_reply(arena, header, raw)
        ok, result = pickle.loads(raw)
        if ok and isinstance(result, dict) and result.get(_SHM_RETRY_KEY):
            # Child could not map the arena: fall back to Pipe for this process.
            self._shm_failed = True
            self._close_arena()
            return self._pipe_roundtrip(conn, name, args)
        return ok, result

    def _start(self) -> Connection:
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe()
        process = ctx.Process(target=_serve, args=(child,), name="ImageGuardLiveModels", daemon=True)
        try:
            process.start()
        except (OSError, RuntimeError) as exc:
            parent.close()
            process.close()
            raise LiveModelProcessError("Không mở được tiến trình gắn mặt.") from exc
        except BaseException:
            parent.close()
            process.close()
            raise
        finally:
            child.close()
        with self._process_lock:
            self._process = process
        self._conn = parent
        threading.Thread(
            target=self._watch_process, args=(process,), name="LiveModelWatchdog", daemon=True,
        ).start()
        return parent

    def _watch_process(self, child: BaseProcess) -> None:
        """Interrupt a pipe read or write even when the request owns the I/O lock."""
        while True:
            closing = self._closed.wait(0.05)
            with self._process_lock:
                if self._process is not child:
                    return
                if closing or (
                    self._deadline is not None and time.monotonic() >= self._deadline
                ):
                    if child.is_alive():
                        with contextlib.suppress(OSError):
                            child.terminate()
                    return

    def _call(self, name: str, *args: Any) -> Any:
        with self._io_lock:
            if name == "warmup_hyperswap" and self._conn is not None:
                return None  # Capture won the race. Never queue work behind it.
            if self._closed.is_set():
                raise RuntimeError("Đã đóng phiên gắn mặt trực tiếp.")
            if self._failure:
                raise LiveModelProcessError(self._failure)
            timeout_s = self._request_timeout_s(name)
            compile_wait = self._uses_tensorrt_provider() and not self._trt_compiled
            completes_startup = name in _TRT_COMPILE_DONE_REQUESTS or (
                name == "warmup_hyperswap" and not (args and args[0] is True)
            )
            heartbeat = (
                self._begin_trt_heartbeat(name, timeout_s) if compile_wait else None
            )
            ok = False
            try:
                try:
                    conn = self._conn if self._conn is not None else self._start()
                    with self._process_lock:
                        if self._closed.is_set():
                            raise RuntimeError("Đã đóng phiên gắn mặt trực tiếp.")
                        self._deadline = time.monotonic() + timeout_s
                    # A stable bytes buffer can be released after a broken Windows pipe.
                    ok, result = self._send_request_roundtrip(conn, name, args)
                except LiveModelProcessError as exc:
                    if name != "warmup_hyperswap":
                        self._failure = str(exc)
                    raise
                except (EOFError, OSError) as exc:
                    message = "Tiến trình gắn mặt bị gián đoạn. Hãy tắt rồi bật lại."
                    # Capture may have already selected its generation and be
                    # waiting on this lock. Let it start a fresh child after a
                    # speculative preload failure. Real frame failures stay sticky.
                    if name != "warmup_hyperswap":
                        self._failure = message
                    self._dispose()
                    raise LiveModelProcessError(message) from exc
                finally:
                    with self._process_lock:
                        self._deadline = None
            finally:
                if heartbeat is not None:
                    self._end_trt_heartbeat(heartbeat)
                    if not ok or completes_startup:
                        with self._status_lock:
                            self._trt_previous_ms = 0.0
            if not ok:
                raise RuntimeError(result)
            if compile_wait and completes_startup:
                self._trt_compiled = True
            return result

    def _dispose(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        with self._process_lock:
            process = self._process
            if process is not None:
                process.join(timeout=0.2)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=1.0)
                if process.is_alive():
                    process.kill()
                    process.join()
                process.close()
                self._process = None
        self._close_arena()

    def request_stop(self) -> None:
        """Signal the IPC watchdog without reaping resources on the caller.

        A CLI owner must still join its request worker and call close(wait=True).
        """
        self._closed.set()

    def close(self, *, wait: bool = False) -> None:
        """Keep Qt shutdown asynchronous. CLI callers can join before interpreter exit."""
        if self._closed.is_set() and not wait:
            return
        self._closed.set()

        def reap() -> None:
            with self._io_lock:
                self._dispose()

        if wait:
            reap()
        else:
            threading.Thread(target=reap, name="LiveModelCleanup", daemon=True).start()


def precompile_tensorrt_engines(
    process: LiveSwapProcess | None = None,
    *,
    donor_path: Path | None = None,
) -> dict[str, Any]:
    """Hook biên dịch trước TensorRT; ``process=None`` tự tạo tiến trình tạm."""
    own_process = process is None
    proc = LiveSwapProcess() if process is None else process
    try:
        return proc.precompile_tensorrt_engines(donor_path=donor_path)
    finally:
        if own_process:
            proc.close()


# ---------------------------------------------------------------------------
# App-wide persistent warm cache: giữ sẵn tiến trình GPU đã nạp mô hình từ lúc
# mở app để mở/đóng Live Demo hay bật/tắt camera gắn mặt tức thì (< 1s).
# ---------------------------------------------------------------------------
_SHARED_POOL_LOCK = threading.Lock()
_SHARED_PROCESS: LiveSwapProcess | None = None
_SHARED_BORROWED = False
_ATEXIT_REGISTERED = False


def _current_provider_choice() -> str:
    return os.environ.get("IMAGEGUARD_SWAP_PROVIDER", "cpu").strip().lower()


def _default_preload_donor() -> Path | None:
    try:
        from imageguard.evaluation.face_swap_demo import list_demo_source_faces

        faces = list_demo_source_faces()
        if faces:
            cand = Path(faces[0][1])
            if cand.is_file():
                return cand
    except Exception:  # noqa: BLE001
        return None
    return None


def preload_live_models_async(
    donor_path: Path | None = None,
    *,
    on_done: Callable[[dict[str, Any]], None] | None = None,
) -> LiveSwapProcess | None:
    """Khởi động ngầm bộ đệm mô hình Live Face-Swap ngay khi mở ứng dụng."""
    global _SHARED_PROCESS, _SHARED_BORROWED, _ATEXIT_REGISTERED

    try:
        from imageguard.evaluation.neural_swap import hyperswap_available

        if not hyperswap_available():
            return None
    except Exception:  # noqa: BLE001
        return None

    choice = _current_provider_choice()
    old_to_close: LiveSwapProcess | None = None
    with _SHARED_POOL_LOCK:
        if not _ATEXIT_REGISTERED:
            atexit.register(shutdown_shared_live_process)
            _ATEXIT_REGISTERED = True
        proc = _SHARED_PROCESS
        if (
            proc is not None
            and not _SHARED_BORROWED
            and (not proc.is_healthy() or proc.provider_choice != choice)
        ):
            old_to_close = proc
            _SHARED_PROCESS = None
            proc = None
        if proc is None:
            proc = LiveSwapProcess()
            _SHARED_PROCESS = proc
            _SHARED_BORROWED = False
    if old_to_close is not None:
        old_to_close.close()
    target_donor = donor_path if donor_path is not None else _default_preload_donor()
    proc.warmup_hyperswap(donor_path=target_donor, on_done=on_done)
    return proc


def shared_live_warm_status() -> dict[str, Any]:
    """Trạng thái bộ đệm mô hình dùng chung toàn app."""
    with _SHARED_POOL_LOCK:
        proc = _SHARED_PROCESS
    if proc is None:
        return {
            "state": "idle",
            "provider_choice": _current_provider_choice(),
            "providers": {},
            "warm_ms": 0.0,
            "error": "",
            "stage": "idle",
            "progress": "",
            "elapsed_ms": 0.0,
            "heartbeat_at": 0.0,
            "heartbeat_count": 0,
            "timeout_s": 0.0,
        }
    return proc.warm_status()


def acquire_shared_live_process(provider_choice: str | None = None) -> tuple[LiveSwapProcess, bool]:
    """Mượn tiến trình mô hình đã nạp sẵn từ bộ đệm app nếu khớp provider.

    Nếu app chưa bật ``preload_live_models_async()`` (ví dụ dialog mở độc lập
    hoặc trong unit test), trả ``(LiveSwapProcess(), False)`` không giữ slot chung.
    """
    global _SHARED_PROCESS, _SHARED_BORROWED, _ATEXIT_REGISTERED

    want = (provider_choice or _current_provider_choice()).strip().lower()
    old_to_close: LiveSwapProcess | None = None
    reused = False
    with _SHARED_POOL_LOCK:
        if not _ATEXIT_REGISTERED:
            atexit.register(shutdown_shared_live_process)
            _ATEXIT_REGISTERED = True
        proc = _SHARED_PROCESS
        if proc is not None and not _SHARED_BORROWED:
            if proc.is_healthy() and proc.provider_choice == want:
                _SHARED_BORROWED = True
                selected = proc
                reused = True
            else:
                old_to_close = proc
                _SHARED_PROCESS = None
                selected = LiveSwapProcess()
        else:
            selected = LiveSwapProcess()
    if old_to_close is not None:
        old_to_close.close()
    return selected, reused


def release_shared_live_process(proc: LiveSwapProcess, *, keep_warm: bool = True) -> None:
    """Trả tiến trình về bộ đệm dùng chung (giữ nóng) hoặc đóng nếu lỗi/đổi provider."""
    global _SHARED_PROCESS, _SHARED_BORROWED

    should_close = False
    want = _current_provider_choice()
    with _SHARED_POOL_LOCK:
        if proc is _SHARED_PROCESS:
            _SHARED_BORROWED = False
            if (
                not keep_warm
                or not proc.is_healthy()
                or proc.provider_choice != want
            ):
                _SHARED_PROCESS = None
                should_close = True
        else:
            should_close = True
    if should_close:
        proc.close()


def replace_shared_live_process(old_proc: LiveSwapProcess) -> LiveSwapProcess:
    """Thay tiến trình dùng chung khi người dùng đổi provider ngay trong Live Demo."""
    global _SHARED_PROCESS, _SHARED_BORROWED

    fresh = LiveSwapProcess()
    with _SHARED_POOL_LOCK:
        if old_proc is _SHARED_PROCESS:
            _SHARED_PROCESS = fresh
            _SHARED_BORROWED = True
    old_proc.close()
    return fresh


def shutdown_shared_live_process() -> None:
    """Đóng sạch tiến trình bộ đệm dùng chung khi thoát ứng dụng."""
    global _SHARED_PROCESS, _SHARED_BORROWED

    with _SHARED_POOL_LOCK:
        proc = _SHARED_PROCESS
        _SHARED_PROCESS = None
        _SHARED_BORROWED = False
    if proc is not None:
        proc.close()
