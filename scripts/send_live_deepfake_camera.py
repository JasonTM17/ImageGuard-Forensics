"""Live: camera chính → gắn mặt Deepfake → OBS Virtual Camera cho Google Meet.

Khác với ``send_deepfake_camera.py`` (phát clip có sẵn), script này mở **webcam
chính**, chạy face-swap theo thời gian thực rồi phát lên OBS Virtual Camera.

Chạy:
    .\\.venv\\Scripts\\python.exe scripts\\send_live_deepfake_camera.py
    .\\.venv\\Scripts\\python.exe scripts\\send_live_deepfake_camera.py --camera 0 --seconds 600

Trong Meet: camera → **OBS Virtual Camera**. Khi script in ``LIVE_STREAMING`` thì
mặt đã được gắn; vài giây đầu hiển thị màn hình "đang khởi động" để không lộ mặt thật.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from imageguard.core.paths import data_root
from imageguard.evaluation.neural_swap import neural_swap_error
from imageguard.evaluation.realtime_swap import RealtimeFaceSwapper
from imageguard.evaluation.tracker_compositor import FaceTrackerCompositor
from imageguard.evaluation.virtual_camera import (
    VirtualCameraError,
    VirtualCameraSender,
)
from imageguard.forensics.ml.face_detect import detect_primary_face_details
from imageguard.ingest.camera import open_camera_capture

_DEFAULT_FACE = data_root() / "deepfake-coc-pilot" / "case-04.png"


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--face", type=Path, default=_DEFAULT_FACE)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", default="hyperswap")
    parser.add_argument("--seconds", type=float, default=600.0, help="0 = vô hạn")
    parser.add_argument("--fps", type=int, default=12)
    args = parser.parse_args(argv)

    face_path = Path(args.face)
    raw = np.fromfile(str(face_path), dtype=np.uint8) if face_path.is_file() else None
    source_bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw is not None else None
    if source_bgr is None:
        print(f"Không đọc được ảnh mặt nguồn: {face_path}", file=sys.stderr)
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
    if not ok or frame0 is None:
        cap.release()
        print("Camera không trả khung.", file=sys.stderr)
        return 2
    h, w = frame0.shape[:2]
    print(f"CAMERA {args.camera} {w}x{h}", flush=True)

    swapper = RealtimeFaceSwapper(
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
    )
    comp = FaceTrackerCompositor(max_jump=1.15, smooth=True, max_missed_frames=3)
    comp_lock = threading.Lock()
    swap_q: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=1)
    stop = threading.Event()
    swap_ready = threading.Event()
    swap_stats = {"count": 0, "ms": 0.0}

    def swap_loop() -> None:
        while not stop.is_set():
            try:
                item = swap_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break
            try:
                t0 = time.perf_counter()
                swapped, meta = swapper.swap(item)
                swap_stats["ms"] = (time.perf_counter() - t0) * 1000.0
                if swapped is not None and meta.get("swapped"):
                    landmarks = np.asarray(meta.get("landmarks"), dtype=np.float32)
                    with comp_lock:
                        comp.update(
                            swapped,
                            landmarks,
                            meta.get("maskf"),
                            face_crop=meta.get("face_crop"),
                            crop_mat=meta.get("crop_mat"),
                            crop_mask=meta.get("crop_mask"),
                            crop_rim=meta.get("crop_rim"),
                        )
                    swap_stats["count"] += 1
                    if not swap_ready.is_set():
                        swap_ready.set()
                        print("SWAP_READY", flush=True)
            except Exception as exc:  # noqa: BLE001 - tiếp tục stream, báo lỗi gọn
                print(f"SWAP_ERROR {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

    sender: VirtualCameraSender | None = None
    swap_thread: threading.Thread | None = None
    frames = 0
    started = time.perf_counter()
    next_t = started
    try:
        sender = VirtualCameraSender(w, h, args.fps)
        print(
            f"VCAM_READY {sender.device} ({sender.backend}) {w}x{h}@{args.fps}fps",
            flush=True,
        )
        swap_thread = threading.Thread(target=swap_loop, name="deepfake-swap", daemon=True)
        swap_thread.start()
        waiting = _placeholder(
            w, h, "Dang khoi dong Deepfake... vui long cho 10-20 giay"
        )
        while True:
            if stop.is_set():
                break
            if args.seconds > 0 and time.perf_counter() - started >= args.seconds:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.02)
                continue
            if swap_ready.is_set():
                det = detect_primary_face_details(frame, 640)
                with comp_lock:
                    shown, _state = comp.composite(
                        frame, None if det is None else det[2]
                    )
            else:
                shown = waiting
            sender.send(shown, pace=False)
            frames += 1
            try:
                swap_q.put_nowait(frame.copy())
            except queue.Full:
                pass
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
        try:
            swap_q.put_nowait(None)
        except queue.Full:
            pass
        if swap_thread is not None:
            swap_thread.join(timeout=5.0)
        with comp_lock:
            comp.reset()
        swapper.close()
        if sender is not None:
            sender.close()
        cap.release()
    print(f"LIVE_STOPPED frames={frames}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
