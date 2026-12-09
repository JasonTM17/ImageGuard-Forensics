"""Cửa sổ xem trực tiếp OBS Virtual Camera — thứ Meet nhìn thấy.

Chạy khi ``send_live_deepfake_camera.py`` đang phát:
    .\\.venv\\Scripts\\python.exe scripts\\preview_virtual_camera.py
Nhấn Q hoặc Esc để đóng.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
import time

import cv2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=1, help="OBS Virtual Camera index")
    args = parser.parse_args(argv)
    cap = cv2.VideoCapture(args.index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"Không mở được camera index {args.index}", file=sys.stderr)
        return 1
    win = "ImageGuard - OBS Virtual Camera (Meet se thay) - Q de dong"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 540)
    with contextlib.suppress(Exception):
        cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
    frames = 0
    t0 = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.02)
                continue
            frames += 1
            fps = frames / max(0.1, time.perf_counter() - t0)
            view = frame.copy()
            cv2.putText(
                view,
                f"OBS Virtual Camera - {fps:.1f} FPS - Meet se thay khung nay",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
