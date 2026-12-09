"""Swap mặt trên một clip offline — chuyển động tự nhiên, không lag realtime.

Dùng khi live CPU bị ~1 giây/khung và compositor làm mất mặt lúc cử động. Cách này
xử lý từng khung rồi xuất video 24/30 fps; phát video đó lên OBS Virtual Camera.

Chạy:
    .\\.venv\\Scripts\\python.exe scripts\\offline_swap_clip.py ^
        --video data\\clips\\real_camera_20261205T192428.mp4 ^
        --face data\\demo_output\\sources\\portrait_p15.jpg ^
        --max-frames 120 --out data\\meeting_guard_demo\\me_clip_p15.mp4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from imageguard.evaluation.neural_swap import NeuralFaceSwapper, neural_swap_error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--face", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="hyperswap")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=120,
        help="Số khung tối đa (0 = toàn bộ; 120 khung ≈ 4–5 giây)",
    )
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--fps", type=float, default=0.0, help="0 = giữ FPS nguồn")
    args = parser.parse_args(argv)

    err = neural_swap_error(args.model)
    if err is not None:
        print(f"Model chưa sẵn sàng: {err}", file=sys.stderr)
        return 2
    raw = np.fromfile(str(args.face), dtype=np.uint8)
    source_bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if source_bgr is None:
        print(f"Không đọc được mặt nguồn: {args.face}", file=sys.stderr)
        return 2
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        print(f"Không mở được video: {args.video}", file=sys.stderr)
        return 2
    fps = float(args.fps) if args.fps > 0 else float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    target = args.max_frames if args.max_frames > 0 else max(1, total)
    if args.start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )
    if not writer.isOpened():
        cap.release()
        print("Không mở được VideoWriter mp4v.", file=sys.stderr)
        return 2
    swapper = NeuralFaceSwapper(model=str(args.model))
    prepared = swapper.prepare_source(source_bgr)
    t0 = time.perf_counter()
    done = 0
    try:
        for idx in range(target):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            out_frame, _meta = swapper.swap(
                frame,
                prepared,
                boost=1,
                preserve_glasses=True,
                blend_mode="laplacian",
                local_shading=True,
                nonrigid_align=True,
            )
            if out_frame is None:
                out_frame = frame
            if out_frame.shape[:2] != (h, w):
                out_frame = cv2.resize(out_frame, (w, h), interpolation=cv2.INTER_AREA)
            writer.write(out_frame)
            done += 1
            if done % 10 == 0:
                elapsed = time.perf_counter() - t0
                print(
                    f"SWAP {done}/{target} · {elapsed / done:.2f}s/khung",
                    flush=True,
                )
    finally:
        writer.release()
        cap.release()
    print(f"OFFLINE_DONE frames={done} out={args.out}", flush=True)
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
