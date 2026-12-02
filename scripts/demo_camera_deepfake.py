"""Đối chứng Deepfake TRỰC TIẾP trên camera sống — một lệnh cho demo.

Luồng: bật camera (webcam + camera USB ngoài) → chụp burst N khung người
thật → gắn mặt Deepfake lên từng khung (YuNet + CIELab + Poisson) → bộ dò
(cues + GenConViT + CoC) nhận diện TỪNG khung gốc vs từng khung giả →
bảng điểm + evidence pack (PNG từng khung, JSON, Markdown, plate slide).

Ví dụ (PowerShell):
  .\\.venv\\Scripts\\python.exe scripts\\demo_camera_deepfake.py --probe
  .\\.venv\\Scripts\\python.exe scripts\\demo_camera_deepfake.py --camera 0 `
    --frames 5 --source-face data\\deepfake-coc-pilot\\case-03.png
  # đa camera (webcam + camera USB ngoài):
  .\\.venv\\Scripts\\python.exe scripts\\demo_camera_deepfake.py --camera 0 1

Không có ``--source-face``: dùng ảnh mặt nguồn mặc định nếu có trên máy.
Camera bận/mở không được sẽ ghi vào failures, không huỷ camera còn lại.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from imageguard.core.paths import data_root
from imageguard.evaluation.face_swap_demo import (
    default_demo_face_paths,
)
from imageguard.forensics.ml.face_detect import yunet_integrity_error


def _load_face(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"Không đọc được ảnh mặt nguồn: {path.name}")
    return bgr


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--camera",
        type=int,
        nargs="+",
        default=[0],
        help="device index một hay nhiều camera: 0 = webcam, >=1 = camera USB "
        "ngoài (mặc định: 0; ví dụ: --camera 0 1)",
    )
    ap.add_argument(
        "--probe",
        action="store_true",
        help="chỉ dò danh sách camera + chẩn đoán quang học từng cổng rồi thoát",
    )
    ap.add_argument(
        "--frames",
        type=int,
        default=5,
        help="số khung burst chụp từ mỗi camera (mặc định 5)",
    )
    ap.add_argument(
        "--interval",
        type=float,
        default=0.6,
        help="khoảng cách giây giữa các khung (mặc định 0,6)",
    )
    ap.add_argument(
        "--source-face",
        type=Path,
        default=None,
        help="ảnh chân dung làm mặt nguồn (mặc định: CoC case-03)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="thư mục evidence (mặc định: data/camera_demo)",
    )
    ap.add_argument(
        "--methods",
        default="deepfake_physics,deepfake,deepfake_ml,deepfake_screen",
        help="bộ dò quét từng khung (mặc định gồm deepfake_physics CFA/SRM/FFT + cues + GenConViT + CoC)",
    )
    ap.add_argument(
        "--neural",
        action="store_true",
        help="ép dùng engine neural (tương thích ngược cho --engine neural)",
    )
    ap.add_argument(
        "--engine",
        choices=("auto", "neural", "poisson"),
        default="auto",
        help="engine ghép mặt (mặc định auto: ưu tiên neural full-face nếu đã tải model)",
    )
    ap.add_argument(
        "--cross-camera",
        action="store_true",
        help="chạy thêm đối chiếu chéo danh tính ArcFace & Physics giữa 2 camera (devices[0], devices[1])",
    )
    args = ap.parse_args()

    if args.probe:
        from imageguard.ingest.camera import probe_camera_details

        print("Dò camera 0..3 (CAP_DSHOW)…")
        for info in probe_camera_details(max_index=4):
            status = "MỞ ĐƯỢC" if info.opened else "không mở được"
            print(
                f"  device {info.index}: {status} "
                f"{info.width}×{info.height} luma={info.mean_luma:.1f} "
                f"nét={info.sharpness:.0f}"
            )
            if info.warning:
                print(f"    ⚠ {info.warning}")
        return 0

    yunet_err = yunet_integrity_error()
    if yunet_err is not None:
        print(f"YuNet chưa sẵn sàng ({yunet_err}) — chạy scripts/download_models.py")
        return 2

    source_path = args.source_face
    if source_path is None:
        _target, source_path = default_demo_face_paths(data_root())
    if source_path is None or not source_path.is_file():
        print("Chưa có ảnh mặt nguồn — dùng --source-face <ảnh chân dung>")
        return 2

    from imageguard.evaluation.camera_deepfake_demo import (
        run_multi_camera_deepfake_control,
    )
    from imageguard.evaluation.neural_swap import neural_swap_error

    engine = (
        "neural"
        if args.neural
        else (
            ("neural" if neural_swap_error() is None else "poisson")
            if args.engine == "auto"
            else args.engine
        )
    )
    out_dir = args.out or (data_root() / "camera_demo")
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    indices = sorted({int(i) for i in args.camera})
    print(
        f"Camera   : device {indices} · {args.frames} khung / {args.interval}s mỗi camera"
    )
    print(f"Mặt nguồn: {source_path.name}")
    print(f"Evidence : {out_dir}")
    print("LƯU Ý: hãy ngồi nhìn thẳng camera trong vài giây…")

    def _progress(frac: float, stage: str) -> None:
        print(f"  [{frac * 100:5.1f}%] {stage}")

    try:
        combined = run_multi_camera_deepfake_control(
            indices,
            _load_face(source_path),
            out_dir,
            frame_count=args.frames,
            frame_interval_s=args.interval,
            methods=methods,
            source_face_label=source_path.name,
            engine=engine,
            progress_cb=_progress,
        )
    except ValueError as exc:
        print(f"LỖI: {exc}")
        return 1

    print()
    print("== KẾT QUẢ ĐỐI CHỨNG ĐA CAMERA ==")
    for device in combined["devices"]:
        for leg in device["legs"]:
            pct = f"{100 * leg['suspicious_ratio']:.1f}%".replace(".", ",")
            print(
                f"  [dev {device['device_index']}] {leg['label']:9s} "
                f"{leg['suspicious_frames']}/{leg['frames']} khung nghi vấn ({pct})"
            )
            for spec, score in leg["mean_scores"].items():
                txt = "—" if score is None else f"{score:.3f}".replace(".", ",")
                print(f"      TB {spec:16s} {txt}")
    for fail in combined["failures"]:
        print(f"  [dev {fail['device_index']}] LỖI: {fail['message']}")
    print()
    print(f"Bảng tổng hợp  : {out_dir / 'camera_multi_control.md'}")
    print(f"Payload JSON    : {out_dir / 'camera_multi_control.json'}")
    print(
        "Evidence/camera: "
        + ", ".join(f"dev{d['device_index']}" for d in combined["devices"])
        + " (camera_control.md + plate + PNG từng khung)"
    )
    if args.cross_camera:
        dev_pair = indices if len(indices) >= 2 else [0, 1]
        from imageguard.evaluation.camera_deepfake_demo import (
            run_cross_camera_deepfake_control,
        )

        print(
            f"\n== ĐỐI CHIẾU ĐA CAMERA ĐỒNG BỘ (dev {dev_pair[0]} vs dev {dev_pair[1]}) =="
        )
        try:
            cross = run_cross_camera_deepfake_control(
                dev_pair[0],
                dev_pair[1],
                _load_face(source_path),
                out_dir / "cross_camera",
                engine=engine,
                progress_cb=_progress,
            )
            rp, fp = cross["real_pair"], cross["fake_pair"]
            print(
                f"  Cặp THẬT     : verdict={rp['verdict']} · ArcFace cos={rp['cos_id']} · suspect={rp['suspect_camera']}"
            )
            print(
                f"  Cặp DEEPFAKE : verdict={fp['verdict']} · ArcFace cos={fp['cos_id']} · suspect={fp['suspect_camera']}"
            )
            print(f"  Plates       : {out_dir / 'cross_camera'}")
        except ValueError as exc:
            print(f"  Bỏ qua cross-camera: {exc}")
    if combined["failures"] and not combined["devices"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
