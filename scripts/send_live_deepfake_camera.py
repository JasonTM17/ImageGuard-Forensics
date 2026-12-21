"""Live: camera chính → gắn mặt Deepfake → OBS Virtual Camera cho Google Meet.

Khác với ``send_deepfake_camera.py`` (phát clip có sẵn), script này mở **webcam
chính**, chạy face-swap theo thời gian thực rồi phát lên OBS Virtual Camera.

Chạy:
    .\\.venv\\Scripts\\python.exe scripts\\send_live_deepfake_camera.py
    .\\.venv\\Scripts\\python.exe scripts\\send_live_deepfake_camera.py --camera 0 --seconds 600

Dùng ``--pipeline v2`` để căn tư thế 3D và ghép trên cùng khung.
OBS nhận bảng chờ khi đang khởi động, mất khuôn mặt hoặc chưa ghép được.
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from imageguard.core.paths import data_root
from imageguard.evaluation.live_metric_pose import metric_pose_enabled
from imageguard.evaluation.neural_swap import neural_swap_error
from imageguard.evaluation.realtime_swap import RealtimeFaceSwapper
from imageguard.evaluation.tracker_compositor import FaceTrackerCompositor
from imageguard.evaluation.virtual_camera import (
    VirtualCameraError,
    VirtualCameraSender,
)
from imageguard.forensics.ml.face_detect import detect_primary_face_details
from imageguard.ingest.camera import _is_valid_bgr_frame, open_camera_capture

_DEFAULT_FACE = data_root() / "deepfake-coc-pilot" / "case-04.png"
_DONOR_BANK_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})
_GRAPH_SESSION_PROVIDERS = frozenset({"", "auto", "cuda"})


def tracker_session_factory(key: str, path: Path):
    """Prefer a fixed CUDA graph tracker session with an ordinary fallback.

    Explicit non-CUDA provider selections skip capture and keep the provider's
    fail-closed ordinary session. Capture failures or disabled graph/binding
    settings also fall back to an ordinary session with the same selection.
    """
    from imageguard.evaluation.face_3dmm import _create_onnx_session
    from imageguard.evaluation.insight_tracker import tracker_graph_session
    from imageguard.evaluation.neural_swap import (
        SWAP_PROVIDER_ENV,
        _io_binding_enabled,
    )

    provider = os.environ.get(SWAP_PROVIDER_ENV, "").strip().lower()
    graph_enabled = (
        provider in _GRAPH_SESSION_PROVIDERS
        and os.environ.get("IMAGEGUARD_LIVE_CUDA_GRAPH", "1").strip() == "1"
        and _io_binding_enabled()
    )
    if graph_enabled:
        try:
            return tracker_graph_session(key, path)
        except Exception:  # noqa: BLE001 - capture support varies; keep ordinary sessions
            return _create_onnx_session(path, prefer_gpu=True)
    return _create_onnx_session(path, prefer_gpu=True)


def _donor_files(path: Path) -> list[Path]:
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


def _resolve_view_synthesizer(spec: str | None):
    from imageguard.evaluation.donor_bank import resolve_view_synthesizer

    return resolve_view_synthesizer(spec)


def _open_donor_bank(path: Path, *, view_synthesizer=None):
    from imageguard.evaluation.donor_bank import DonorLatentBank

    return DonorLatentBank(path, view_synthesizer=view_synthesizer)


def _placeholder(width: int, height: int, text: str) -> np.ndarray:
    frame = np.full((height, width, 3), 18, np.uint8)
    cv2.putText(
        frame,
        text,
        (max(10, width // 20), height // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (220, 220, 220),
        2,
        cv2.LINE_AA,
    )
    return frame


def _virtual_output(camera, candidate, state, waiting):
    # Both "none" and "held" can return the unmodified input from composite().
    if state != "pasted" or candidate is None or np.shares_memory(camera, candidate):
        return waiting
    return candidate


_V2_HOLD_SECONDS = 0.25
_V1_HOLD_SECONDS = 0.35
_V1_SHUTDOWN_SECONDS = 2.5
_MAX_SWAP_ERRORS = 5


def _metric_hold_output(latest, captured_at, last_loss, hold_seconds=_V2_HOLD_SECONDS):
    """Return the latest full 3D composite while fresh from its finish time.

    ``latest`` is ``(finished_at, captured_at, output)``. Freshness is measured
    from when the worker finished, not from the input frame timestamp, so a
    normal 60-150ms queue+inference delay still shows the complete pasted frame
    instead of degrading to a 2D five-point reprojection or a placeholder.
    For v1 the original texture completion time caps all its reprojections.
    """
    if latest is None:
        return None
    finished_at, captured, output = latest
    if captured <= last_loss:
        return None
    age = captured_at - finished_at
    if not 0.0 <= age <= hold_seconds:
        return None
    return output


def _v1_texture_fresh(last_swap_at, captured_at, last_loss, hold_seconds=_V1_HOLD_SECONDS):
    if last_swap_at <= 0.0 or last_swap_at <= last_loss:
        return False
    age = captured_at - last_swap_at
    return 0.0 <= age <= hold_seconds


@dataclass(frozen=True, eq=False)
class _V1Texture:
    """A generated crop with its source capture and completion clocks."""

    captured: float
    finished: float
    image: np.ndarray
    meta: dict

    def install(self, comp: FaceTrackerCompositor) -> None:
        comp.update(
            self.image,
            np.asarray(self.meta.get("landmarks"), dtype=np.float32),
            self.meta.get("maskf"),
            face_crop=self.meta.get("face_crop"),
            crop_mat=self.meta.get("crop_mat"),
            crop_mask=self.meta.get("crop_mask"),
            crop_rim=self.meta.get("crop_rim"),
        )


def _put_latest(pending: queue.Queue, item) -> None:
    """One producer, one worker, at most one queued capture or stop marker."""
    try:
        pending.put_nowait(item)
    except queue.Full:
        try:
            pending.get_nowait()
        except queue.Empty:
            pass  # The worker took the previous item in the meantime.
        pending.put_nowait(item)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--face", type=Path, default=_DEFAULT_FACE)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default="hyperswap")
    parser.add_argument("--seconds", type=float, default=600.0, help="0 = vô hạn")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--pipeline", choices=("v1", "v2"), default="v2" if metric_pose_enabled() else "v1")
    parser.add_argument(
        "--provider",
        choices=("auto", "cpu", "cuda", "tensorrt"),
        default=None,
        help="Execution provider cho swap (mặc định auto: ưu tiên GPU, fallback CPU)",
    )
    parser.add_argument(
        "--donor-view-synth",
        "--donor-view-synthesizer",
        dest="donor_view_synth",
        default=None,
        metavar="MODULE:CALLABLE",
        help=(
            "Hàm tổng hợp góc nhìn (image_bgr, yaw_deg) cho DonorLatentBank khi "
            "--face là thư mục; dạng module:callable, builtin/liveportrait4d "
            "(LivePortrait 4D nếu có weights) hoặc off/none"
        ),
    )
    args = parser.parse_args(argv)
    if args.fps <= 0:
        parser.error("--fps phải lớn hơn 0")

    # Spawned workers read the pipeline/view-synth from their environment. An
    # explicit CLI selection must win over inherited settings in both processes.
    key = "IMAGEGUARD_LIVE_3D_PIPELINE"
    previous = os.environ.get(key)
    os.environ[key] = args.pipeline
    synth_key = "IMAGEGUARD_DONOR_VIEW_SYNTH"
    previous_synth = os.environ.get(synth_key)
    if args.donor_view_synth is not None:
        os.environ[synth_key] = args.donor_view_synth
    prov_key = "IMAGEGUARD_SWAP_PROVIDER"
    previous_provider = os.environ.get(prov_key)
    provider_arg = getattr(args, "provider", None)
    if provider_arg is not None:
        os.environ[prov_key] = provider_arg
    elif previous_provider is None:
        # Match the desktop launcher: use GPU when available instead of
        # silently falling back to the ~0.7s/frame CPU path.
        os.environ[prov_key] = "auto"
    try:
        return _run(args)
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
        if args.donor_view_synth is not None:
            if previous_synth is None:
                os.environ.pop(synth_key, None)
            else:
                os.environ[synth_key] = previous_synth
        if provider_arg is not None or previous_provider is None:
            if previous_provider is None:
                os.environ.pop(prov_key, None)
            else:
                os.environ[prov_key] = previous_provider


def _run(args: argparse.Namespace) -> int:
    synth_spec = (
        getattr(args, "donor_view_synth", None)
        if getattr(args, "donor_view_synth", None) is not None
        else os.environ.get("IMAGEGUARD_DONOR_VIEW_SYNTH")
    )
    try:
        view_synthesizer = _resolve_view_synthesizer(synth_spec)
    except (ValueError, TypeError, AttributeError, ImportError) as exc:
        print(f"view_synthesizer không hợp lệ: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    face_path = Path(args.face)
    donor_files = _donor_files(face_path)
    face_file = donor_files[0] if donor_files else face_path
    raw = np.fromfile(str(face_file), dtype=np.uint8) if face_file.is_file() else None
    source_bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw is not None else None
    if source_bgr is None:
        print(f"Không đọc được ảnh mặt nguồn: {face_file}", file=sys.stderr)
        return 2
    if neural_swap_error(args.model) is not None:
        print(
            f"Model {args.model} chưa sẵn sàng: {neural_swap_error(args.model)}",
            file=sys.stderr,
        )
        return 2

    cap = open_camera_capture(args.camera)
    if not cap.isOpened():
        cap.release()
        print(f"Không mở được camera {args.camera}", file=sys.stderr)
        return 2
    ok, frame0 = cap.read()
    if not ok or not _is_valid_bgr_frame(frame0):
        cap.release()
        print("Camera không trả khung BGR hợp lệ.", file=sys.stderr)
        return 2
    h, w = frame0.shape[:2]
    print(f"CAMERA {args.camera} {w}x{h}", flush=True)

    metric = args.pipeline == "v2"
    donor_bank = None
    if not metric and face_path.is_dir():
        try:
            donor_bank = _open_donor_bank(
                face_path, view_synthesizer=view_synthesizer
            )
        except Exception as exc:  # noqa: BLE001 - báo rõ lỗi cấu hình nguồn
            print(
                f"Không nạp được ngân hàng ảnh nguồn: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            cap.release()
            return 2
    swapper = None if metric else RealtimeFaceSwapper(
        source_bgr,
        model=str(args.model),
        boost=1,
        mask_every=10,
        jump_frac=0.22,
        use_xseg=True,
        use_laplacian=True,
        detect_max_side=480,
        async_mask=True,
        max_reproj_px=5.5,
        donor_bank=donor_bank,
    )
    comp = FaceTrackerCompositor(
        max_jump=1.15, smooth=True, max_missed_frames=3,
        fade_seconds=0.0 if metric else 0.18, live_relight=metric, coherent_3d_mode=metric,
        model_eyes=metric,
    )
    # Only the render worker touches the compositor. The camera thread never
    # waits on detection, model IPC, or a compositor lock to publish a frame.
    state_lock = threading.Lock()
    swap_q: queue.Queue[tuple[float, np.ndarray] | None] = queue.Queue(maxsize=1)
    render_q: queue.Queue[tuple[float, np.ndarray] | None] = queue.Queue(maxsize=1)
    stop = threading.Event()
    swap_ready = threading.Event()
    swap_stats = {"count": 0, "ms": 0.0}
    latest: tuple[float, float, np.ndarray] | None = None
    last_loss = 0.0
    texture: _V1Texture | None = None
    model_process = None
    worker_failed = threading.Event()

    def cleanup(name, callback, **kwargs) -> None:
        try:
            callback(**kwargs)
        except Exception as exc:  # noqa: BLE001 - keep releasing independent resources
            worker_failed.set()
            print(f"CLEANUP_ERROR {name} {type(exc).__name__}", file=sys.stderr, flush=True)

    def metric_loop() -> None:
        nonlocal latest
        try:
            from imageguard.evaluation.face_3dmm import Unified3DTracker
            from imageguard.evaluation.live_3d_frame import (
                LiveForeground,
                render_metric_frame,
            )

            model_process.prepare_realtime(face_path, args.model, False, 1)
            if stop.is_set():
                return
            foreground = LiveForeground()
            # Discover local ONNX weights through a graph-preferred session
            # factory: when the InsightFace stack exists, combine its pose with
            # MediaPipe's dense 478-point surface; when weights or graph
            # sessions are unavailable, fall back to ordinary sessions and then
            # to Unified3DTracker's MediaPipe fallback.
            with Unified3DTracker(
                model_dir=None,
                use_insightface=True,
                hybrid_dense=True,
                session_factory=tracker_session_factory,
            ) as tracker:
                while not stop.is_set():
                    item = swap_q.get()
                    if item is None or stop.is_set():
                        break
                    started_at = time.perf_counter()
                    captured, image = item
                    with state_lock:
                        if captured <= last_loss:
                            continue
                    output = render_metric_frame(
                        image, tracker, model_process, comp,
                        timestamp_ms=round(captured * 1000),
                        foreground=foreground,
                    )
                    finished_at = time.perf_counter()
                    with state_lock:
                        if captured <= last_loss or stop.is_set():
                            continue
                        latest = (finished_at, captured, output) if output is not None else None
                    if output is not None:
                        swap_stats["count"] += 1
                        swap_stats["ms"] = (time.perf_counter() - started_at) * 1000.0
                        if not swap_ready.is_set():
                            swap_ready.set()
                            print("SWAP_READY", flush=True)
        except Exception as exc:  # noqa: BLE001 - terminate the sender on any worker failure
            if not stop.is_set():
                print(f"SWAP_ERROR {type(exc).__name__}", file=sys.stderr, flush=True)
                worker_failed.set()
        finally:
            stop.set()
            cleanup("compositor", comp.reset)

    def swap_loop() -> None:
        nonlocal texture
        swap_errors = 0
        while not stop.is_set():
            item = swap_q.get()
            if item is None or stop.is_set():
                break
            try:
                t0 = time.perf_counter()
                captured, image = item
                with state_lock:
                    if captured <= last_loss:
                        continue
                swapped, meta = swapper.swap(image)
                swap_stats["ms"] = (time.perf_counter() - t0) * 1000.0
                if swapped is not None and meta.get("swapped"):
                    with state_lock:
                        if captured <= last_loss or stop.is_set():
                            continue
                        texture = _V1Texture(captured, time.perf_counter(), swapped, meta)
                    swap_errors = 0
                    swap_stats["count"] += 1
                    if not swap_ready.is_set():
                        swap_ready.set()
                        print("SWAP_READY", flush=True)
                else:
                    swap_errors = 0
            except Exception as exc:  # noqa: BLE001 - báo lỗi và dừng khi lỗi kéo dài
                swap_errors += 1
                print(f"SWAP_ERROR {type(exc).__name__}", file=sys.stderr, flush=True)
                if swap_errors >= _MAX_SWAP_ERRORS:
                    worker_failed.set()
                    break

    def run_v1_swap() -> None:
        # Only this worker can know when the native swap call has returned.
        # A timed-out sender must not close a model still in use here.
        try:
            swap_loop()
        finally:
            cleanup("swapper", swapper.close)

    def render_loop() -> None:
        nonlocal latest, last_loss, texture
        installed = None
        try:
            while not stop.is_set():
                # Keep replacing targets during startup. Once a swap is ready
                # even a paused camera has its last captured image available.
                swap_ready.wait()
                item = render_q.get()
                if item is None or stop.is_set():
                    break
                captured, image = item
                with state_lock:
                    source, loss = texture, last_loss
                if (
                    source is None or not loss < source.captured <= captured
                    or not _v1_texture_fresh(source.finished, time.perf_counter(), loss)
                ):
                    continue
                det = detect_primary_face_details(image, 640)
                if stop.is_set():
                    break
                with state_lock:
                    loss = last_loss
                if source.captured <= loss:
                    continue
                if det is None:
                    comp.reset()
                    installed = None
                    with state_lock:
                        last_loss = max(last_loss, captured)
                        latest = None
                        if texture is not None and texture.captured <= last_loss:
                            texture = None
                    continue
                now = time.perf_counter()
                if not _v1_texture_fresh(source.finished, now, loss):
                    continue
                if installed is not None and not _v1_texture_fresh(installed.finished, now, loss):
                    comp.reset()
                    installed = None
                if installed is not source:
                    source.install(comp)
                    installed = source
                candidate, state = comp.composite(image, det[2])
                output = _virtual_output(image, candidate, state, None)
                with state_lock:
                    # A bad capture can arrive during YuNet or composition.
                    # Reprojection must not renew the original texture lifetime.
                    if source.captured > last_loss and not stop.is_set():
                        latest = (source.finished, captured, output) if output is not None else None
        except Exception as exc:  # noqa: BLE001 - never continue publishing after detector failure
            if not stop.is_set():
                print(f"DETECT_ERROR {type(exc).__name__}", file=sys.stderr, flush=True)
                worker_failed.set()
        finally:
            cleanup("compositor", comp.reset)

    sender: VirtualCameraSender | None = None
    swap_thread: threading.Thread | None = None
    render_thread: threading.Thread | None = None
    frames = 0
    started = time.perf_counter()
    next_t = started
    try:
        sender = VirtualCameraSender(w, h, args.fps)
        print(
            f"VCAM_READY {sender.device} ({sender.backend}) {w}x{h}@{args.fps}fps",
            flush=True,
        )
        if metric:
            from imageguard.evaluation.live_swap_process import LiveSwapProcess

            model_process = LiveSwapProcess()
        else:
            render_thread = threading.Thread(target=render_loop, name="v1-reproject", daemon=True)
            render_thread.start()
        swap_thread = threading.Thread(
            target=metric_loop if metric else run_v1_swap, name="deepfake-swap", daemon=True,
        )
        swap_thread.start()
        waiting = _placeholder(
            w, h, "Dang cho khung hinh da ghep..."
        )
        while True:
            if stop.is_set() or worker_failed.is_set():
                break
            if args.seconds > 0 and time.perf_counter() - started >= args.seconds:
                break
            ok, frame = cap.read()
            captured_at = time.perf_counter()
            if not ok or not _is_valid_bgr_frame(frame):
                with state_lock:
                    last_loss = captured_at
                    latest = None
                    texture = None
                    swap_ready.clear()
                sender.send(waiting, pace=False)
                time.sleep(1.0 / args.fps)
                continue
            with state_lock:
                last, loss = latest, last_loss
            held = _metric_hold_output(
                last, captured_at, loss, _V2_HOLD_SECONDS if metric else _V1_HOLD_SECONDS,
            )
            sender.send(held if held is not None else waiting, pace=False)
            frames += 1
            # Both consumers read the same owned camera snapshot. A new swap
            # finishing during detection belongs to a later projection.
            snapshot = frame.copy()
            if not metric:
                _put_latest(render_q, (captured_at, snapshot))
            _put_latest(swap_q, (captured_at, snapshot))
            next_t += 1.0 / max(1, args.fps)
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.perf_counter()
            if frames % max(1, args.fps * 3) == 0:
                fps = frames / max(0.1, time.perf_counter() - started)
                print(
                    f"LIVE_STREAMING frames={frames} fps={fps:.1f} "
                    f"swaps={swap_stats['count']} swap_ms={swap_stats['ms']:.0f}",
                    flush=True,
                )
    except KeyboardInterrupt:
        print("LIVE_STOPPED bởi người dùng", flush=True)
    except VirtualCameraError as exc:
        print(f"VCAM_ERROR {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        stop.set()
        swap_ready.set()
        _put_latest(swap_q, None)
        _put_latest(render_q, None)
        # Workers only own frame copies. Neither device needs to wait for a
        # native detector, compositor or swap call to return.
        if sender is not None:
            cleanup("virtual_camera", sender.close)
        cleanup("camera", cap.release)
        if not metric:
            deadline = time.perf_counter() + _V1_SHUTDOWN_SECONDS
            for worker in (swap_thread, render_thread):
                if worker is None or worker.ident is None:
                    continue
                worker.join(timeout=max(0.0, deadline - time.perf_counter()))
                if worker.is_alive():
                    worker_failed.set()
                    print(f"V1_STOP_TIMEOUT {worker.name}", file=sys.stderr, flush=True)
            if swap_thread is None or swap_thread.ident is None:
                # Startup failed before ownership passed to run_v1_swap.
                cleanup("swapper", swapper.close)
        elif swap_thread is not None and swap_thread.ident is not None:
            # Give an ordinary request a chance to finish. A stuck pipe
            # needs the watchdog, never concurrent disposal of its arena.
            swap_thread.join(timeout=0.25)
            if swap_thread.is_alive():
                model_process.request_stop()
                swap_thread.join()
        if model_process is not None:
            cleanup("model_process", model_process.close, wait=True)
    print(f"LIVE_STOPPED frames={frames}", flush=True)
    return int(worker_failed.is_set())


if __name__ == "__main__":
    sys.exit(main())
