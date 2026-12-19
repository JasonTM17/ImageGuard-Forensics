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
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from imageguard.evaluation.face_mesh import FaceDetection

_REQUEST_TIMEOUT_S = 45.0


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
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Cắt vùng mặt đủ rộng quanh mốc để giảm băng thông IPC cho ``crop_only=True``.

    Vùng đệm >= 2,85× khoảng cách hai mắt + 32 px bao trùm mọi góc xoay của
    khung 256×256 ``warpAffine`` (kể cả ``INTER_CUBIC``) nên pixel crop sinh ra
    trùng khít 100% với truyền nguyên khung 720p/1080p, đồng thời giữ nguyên hệ
    tọa độ toàn khung khi dán lại vào canvas tái sử dụng ở tiến trình con.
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
    x0 = max(0, int(np.floor(min_x)))
    y0 = max(0, int(np.floor(min_y)))
    x1 = min(w, int(np.ceil(max_x)))
    y1 = min(h, int(np.ceil(max_y)))
    if x1 <= x0 or y1 <= y0:
        return None
    if (x1 - x0) * (y1 - y0) > int(0.85 * h * w):
        return None
    return np.ascontiguousarray(frame[y0:y1, x0:x1]), (x0, y0, h, w)


class _LiveModels:
    """Native objects stay in the child, including masks and landmark state."""

    def __init__(self) -> None:
        self._fast_cache: dict[tuple[Path, int, int, str, bool], Any] = {}
        self._fast: Any = None
        self._fast_generation: int | None = None
        self._full_cache: dict[str, Any] = {}
        self._full_key: tuple[Path, int, int, str] | None = None
        self._full_source: dict[str, Any] | None = None
        self._full: Any = None
        self._filter: Any = None
        self._generation: int | None = None
        self._transport = _LiveTransport.from_environment()
        self._hyper_primed = False
        self._roi_canvas: np.ndarray | None = None
        self._shared_generated_mesh: Any = None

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
        from imageguard.evaluation.neural_swap import active_session_providers

        active_ep = active_session_providers().get("hyperswap", [])[:1]
        if active_ep not in (["CUDAExecutionProvider"], ["TensorrtExecutionProvider"]):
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
            load_cached_donor_embedding,
            save_cached_donor_embedding,
        )
        from imageguard.evaluation.realtime_swap import RealtimeFaceSwapper

        key = (*_source_key(path), model, restore)
        swapper = self._fast_cache.get(key)
        if swapper is None:
            if len(self._fast_cache) >= 4:
                oldest = self._fast_cache.pop(next(iter(self._fast_cache)))
                # Giữ nguyên shared FaceMeshTracker(still=True) giữa các ảnh nguồn.
                if getattr(oldest, "_generated_mesh", None) is self._shared_generated_mesh:
                    oldest._generated_mesh = None
                with contextlib.suppress(Exception):
                    oldest.close()
            cached_emb = load_cached_donor_embedding(key[0], model)
            donor_img = (
                np.zeros((1, 1, 3), dtype=np.uint8)
                if cached_emb is not None
                else _read_donor(key[0])
            )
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
                max_reproj_px=5.5,
                prefer_model_mask=(model == "hyperswap"),
                source_embedding=cached_emb,
            )
            if cached_emb is None and getattr(swapper, "_embedding", None) is not None:
                save_cached_donor_embedding(key[0], model, swapper._embedding)
            # Keep tracker creation on its owner thread. Never let a dummy
            # inference compete with a real frame or touch the temporal state.
            prefetch = None
            if model == "hyperswap" and not restore:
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
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        result, meta = self._fast.swap(
            frame, crop_only=crop_only, mesh_landmarks=mesh, face_detection=detection,
        )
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
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        x0, y0, h, w = bounds
        if self._roi_canvas is None or self._roi_canvas.shape != (h, w, 3):
            self._roi_canvas = np.zeros((h, w, 3), dtype=np.uint8)
        rh, rw = int(roi.shape[0]), int(roi.shape[1])
        self._roi_canvas[y0 : y0 + rh, x0 : x0 + rw] = roi
        return self.swap_realtime(self._roi_canvas, crop_only, mesh, detection)

    def prepare_full(self, path: Path, goal: str, generation: int) -> None:
        from imageguard.evaluation.neural_swap import OneEuroLandmarkFilter
        from imageguard.evaluation.swap_goals import build_swapper

        swapper = self._full_cache.get(goal)
        if swapper is None:
            swapper, _ = build_swapper(goal, allow_fallback=True)
            self._full_cache[goal] = swapper
        key = (*_source_key(path), goal)
        if self._full_key != key:
            self._full_source = swapper.prepare_source(_read_donor(key[0]))
            self._full_key = key
        if self._generation != generation:
            self._filter = OneEuroLandmarkFilter(fps=12.0)
            self._generation = generation
        self._full = swapper

    def swap_full(
        self, frame: np.ndarray, face_detection: FaceDetection | None = None,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        return self._full.swap(
            frame, self._full_source, boost=1, landmark_filter=self._filter,
            face_detection=face_detection,
        )

    def close(self) -> None:
        for swapper in self._fast_cache.values():
            if getattr(swapper, "_generated_mesh", None) is self._shared_generated_mesh:
                swapper._generated_mesh = None
            with contextlib.suppress(Exception):
                swapper.close()
        self._fast_cache.clear()
        self._fast = None
        if self._shared_generated_mesh is not None:
            with contextlib.suppress(Exception):
                self._shared_generated_mesh.close()
            self._shared_generated_mesh = None
        self._roi_canvas = None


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


def _serve(conn: Connection) -> None:
    if sys.platform == "win32":
        with contextlib.suppress(Exception):
            import ctypes

            kernel32 = ctypes.windll.kernel32
            kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00008000)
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
    }
    try:
        with conn:
            while True:
                name, args = pickle.loads(conn.recv_bytes())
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
        self._realtime_restore = False
        self._provider_choice = os.environ.get("IMAGEGUARD_SWAP_PROVIDER", "cpu").strip().lower()
        self._status_lock = threading.Lock()
        self._warm_state = "idle"
        self._warm_providers: dict[str, list[str]] = {}
        self._warm_ms = 0.0
        self._warm_error = ""
        self._warm_callbacks: list[Callable[[dict[str, Any]], None]] = []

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

    def warm_status(self) -> dict[str, Any]:
        with self._status_lock:
            return {
                "state": self._warm_state,
                "provider_choice": self._provider_choice,
                "providers": {k: list(v) for k, v in self._warm_providers.items()},
                "warm_ms": self._warm_ms,
                "error": self._warm_error,
            }

    def subscribe_warm_done(self, on_done: Callable[[dict[str, Any]], None]) -> None:
        """Nhận thông báo khi tiến trình nạp sẵn hoàn tất (gọi ngay nếu đã xong)."""
        snap: dict[str, Any] | None = None
        with self._status_lock:
            if self._warm_state in ("ready", "failed"):
                snap = {
                    "state": self._warm_state,
                    "provider_choice": self._provider_choice,
                    "providers": {k: list(v) for k, v in self._warm_providers.items()},
                    "warm_ms": self._warm_ms,
                    "error": self._warm_error,
                }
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
                        snapshot = {
                            "state": self._warm_state,
                            "provider_choice": self._provider_choice,
                            "providers": {k: list(v) for k, v in self._warm_providers.items()},
                            "warm_ms": self._warm_ms,
                            "error": self._warm_error,
                        }
                    else:
                        self._warm_callbacks.append(on_done)
                        snapshot = None
                else:
                    snapshot = None
                already_started = True
            else:
                self._warmup_started = True
                self._warm_state = "warming"
                self._warm_error = ""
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
                    self._warm_error = err
                else:
                    self._warm_state = "ready"
                    if isinstance(result, dict):
                        provs = result.get("providers")
                        if isinstance(provs, dict):
                            self._warm_providers = {str(k): list(v) for k, v in provs.items()}
                        ms_val = result.get("warm_ms")
                        if isinstance(ms_val, (int, float)):
                            self._warm_ms = float(ms_val)
                snap = {
                    "state": self._warm_state,
                    "provider_choice": self._provider_choice,
                    "providers": {k: list(v) for k, v in self._warm_providers.items()},
                    "warm_ms": self._warm_ms,
                    "error": self._warm_error,
                }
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
                self._warm_callbacks.clear()

    def prepare_realtime(self, path: Path, model: str, restore: bool, generation: int) -> None:
        self._select_generation(generation)
        self._realtime_restore = bool(restore)
        self._call("prepare_realtime", path, model, restore, generation)

    def prepare_full(self, path: Path, goal: str, generation: int) -> None:
        self._select_generation(generation)
        self._call("prepare_full", path, goal, generation)

    def swap(
        self, frame: np.ndarray, *, crop_only: bool,
        mesh_landmarks: np.ndarray | None = None, face_detection: Any = None,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        if (
            crop_only
            and not self._realtime_restore
            and self._transport.compact_frame_request
            and face_detection is not None
        ):
            packed = _compact_frame_roi(frame, face_detection, mesh_landmarks)
            if packed is not None:
                roi, bounds = packed
                return self._call(
                    "swap_realtime_roi", roi, bounds, crop_only, mesh_landmarks, face_detection
                )
        return self._call("swap_realtime", frame, crop_only, mesh_landmarks, face_detection)

    def swap_full(
        self, frame: np.ndarray, face_detection: FaceDetection | None = None,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        return self._call("swap_full", frame, face_detection)

    def _select_generation(self, generation: int) -> None:
        if generation != self._generation:
            self._generation = generation
            self._failure = ""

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
            try:
                conn = self._conn if self._conn is not None else self._start()
                with self._process_lock:
                    if self._closed.is_set():
                        raise RuntimeError("Đã đóng phiên gắn mặt trực tiếp.")
                    self._deadline = time.monotonic() + _REQUEST_TIMEOUT_S
                # A stable bytes buffer can be released after a broken Windows pipe.
                conn.send_bytes(pickle.dumps((name, args), protocol=pickle.HIGHEST_PROTOCOL))
                ok, result = pickle.loads(conn.recv_bytes())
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
        if not ok:
            raise RuntimeError(result)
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

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()

        def reap() -> None:
            with self._io_lock:
                self._dispose()

        threading.Thread(target=reap, name="LiveModelCleanup", daemon=True).start()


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
