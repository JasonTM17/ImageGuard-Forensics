"""Phát clip Deepfake lên OBS Virtual Camera để Google Meet/Zoom nhận làm webcam.

Chạy:
    .\\.venv\\Scripts\\python.exe scripts\\send_deepfake_camera.py
    .\\.venv\\Scripts\\python.exe scripts\\send_deepfake_camera.py --video <clip.mp4>

Sau khi thấy dòng ``VCAM_READY``:
  1. Google Meet → biểu tượng camera → chọn **OBS Virtual Camera**.
  2. Nếu chưa thấy camera, refresh trang Meet (F5) khi script vẫn đang chạy.

Ctrl+C để dừng. Script chỉ phát clip lên camera ảo; không ghi âm, không gửi cloud.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from imageguard.core.paths import data_root
from imageguard.evaluation.virtual_camera import (
    VirtualCameraError,
    VirtualCameraSender,
    virtual_camera_available,
)

_DEFAULT_VIDEO = data_root() / "video_demo" / "webcam_face_deepfake.mp4"


def _probe() -> int:
    ok, detail = virtual_camera_available()
    print(("OK " if ok else "FAIL ") + detail)
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=_DEFAULT_VIDEO)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Giây cần phát; 0 = phát đến khi Ctrl+C",
    )
    parser.add_argument("--probe", action="store_true", help="Chỉ kiểm tra backend")
    args = parser.parse_args(argv)

    if args.probe:
        return _probe()

    video = Path(args.video)
    if not video.is_file():
        print(f"Không thấy clip: {video}", file=sys.stderr)
        return 2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"Không mở được clip: {video}", file=sys.stderr)
        return 2

    sender: VirtualCameraSender | None = None
    started = time.perf_counter()
    frames = 0
    try:
        sender = VirtualCameraSender(args.width, args.height, args.fps)
        print(
            f"VCAM_READY {sender.device} ({sender.backend}) "
            f"{sender.width}x{sender.height}@{sender.fps}fps",
            flush=True,
        )
        print(
            "Trong Meet: camera → OBS Virtual Camera. Refresh Meet nếu chưa thấy.",
            flush=True,
        )
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            sender.send(frame, pace=True)
            frames += 1
            if frames % max(1, args.fps * 5) == 0:
                elapsed = time.perf_counter() - started
                print(
                    f"VCAM_STREAMING frames={frames} elapsed={elapsed:.1f}s",
                    flush=True,
                )
            if args.duration > 0 and time.perf_counter() - started >= args.duration:
                break
    except KeyboardInterrupt:
        print("VCAM_STOPPED bởi người dùng", flush=True)
    except VirtualCameraError as exc:
        print(f"VCAM_ERROR {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        if sender is not None:
            sender.close()
        cap.release()
    print(f"VCAM_STOPPED frames={frames}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
