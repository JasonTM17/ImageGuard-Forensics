"""Chạy đối chứng khép kín cấp VIDEO: bản gốc vs bản gắn mặt Deepfake.

Evidence pack xuất ra ``--out`` (mặc định ``data/video_demo/``):
  - ``<video>_deepfake.mp4``  — bản video đã ghép mặt (YuNet + CIELab + Poisson)
  - ``<video>_control.json``  — payload tổng hợp hai chân đối chứng
  - ``<video>_control.md``    — báo cáo Markdown (bảng so sánh điểm từng bộ dò)
  - ``<video>_control_plate.png`` — plate hai cột khung đại diện (cho slide)

Ví dụ (PowerShell):
  .\\.venv\\Scripts\\python.exe scripts\\demo_video_deepfake.py <video.mp4> `
    --source-face data\\deepfake-coc-pilot\\case-03.png --max-frames 16

Không có ``--source-face``: dùng ảnh nguồn mặc định nếu có trên máy
(CoC case-03). YuNet phải khả dụng (``models/face_detection_yunet_*.onnx``).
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


def _print_video_summary(payload: dict, out_dir: Path) -> None:
    print()
    print("== KẾT QUẢ ĐỐI CHỨNG ==")
    for leg in payload["legs"]:
        pct = f"{100 * leg['suspicious_ratio']:.1f}%".replace(".", ",")
        print(
            f"  {leg['label']:9s} {leg['video_name']}: {leg['overall']} — "
            f"{leg['suspicious_frames']}/{leg['sampled_frames']} khung ({pct})"
        )
        for spec, score in leg["mean_scores"].items():
            txt = "—" if score is None else f"{score:.3f}".replace(".", ",")
            print(f"      TB {spec:16s} {txt}")
    print()
    files = payload["evidence_files"]
    print(f"Báo cáo Markdown : {out_dir / files['markdown']}")
    print(f"Payload JSON     : {out_dir / files['json']}")
    if files["plate"]:
        print(f"Plate slide      : {out_dir / files['plate']}")
    print(f"Video deepfake   : {out_dir / files['fake_video']}")


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Đối chứng khép kín: quét video gốc vs video gắn mặt Deepfake",
    )
    ap.add_argument("video", type=Path, help="file video đầu vào (mp4/avi/mkv…)")
    ap.add_argument(
        "--source-face",
        type=Path,
        default=None,
        help="ảnh chân dung làm mặt nguồn gắn vào (mặc định: CoC case-03 nếu có)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="thư mục xuất evidence pack (mặc định: data/video_demo)",
    )
    ap.add_argument(
        "--methods",
        default="deepfake_physics,deepfake,deepfake_ml,deepfake_screen",
        help="bộ dò quét từng khung (mặc định: physics + cues + GenConViT + CoC)",
    )
    ap.add_argument(
        "--max-frames",
        type=int,
        default=16,
        help="số khung lấy mẫu mỗi chân (mặc định 16 để demo nhanh)",
    )
    ap.add_argument(
        "--engine",
        choices=("auto", "neural", "poisson"),
        default="auto",
        help="engine ghép mặt (auto: ưu tiên neural full-face nếu đã tải model)",
    )
    ap.add_argument(
        "--swap-goal",
        choices=("identity", "reconstruction"),
        default="identity",
        help=(
            "mục tiêu neural swap: identity = InSwapper-128 khớp nguồn nhất "
            "(mặc định); reconstruction = HyperSwap-256"
        ),
    )
    ap.add_argument(
        "--neural",
        action="store_true",
        help="ép dùng engine neural (tương thích ngược cho --engine neural)",
    )
    ap.add_argument(
        "--boost",
        type=int,
        default=1,
        choices=(1, 2, 4),
        help=(
            "pixel-boost neural cho video (1 = nhanh & cos_src ~0,75; "
            "2 = nét hơn; 4 = tối đa)"
        ),
    )
    ap.add_argument(
        "--enhance",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="GFPGAN 1.4 phục hồi 512px (mặc định tắt để giữ nguyên danh tính nguồn)",
    )
    ap.add_argument(
        "--lossless",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "xuất FFV1 (.mkv) không nén mất mát (mặc định bật khi engine neural "
            "hoặc đầu vào .mkv)"
        ),
    )
    ap.add_argument(
        "--max-synth-frames",
        type=int,
        default=None,
        help="giới hạn số khung đầu tiên đem tổng hợp deepfake (mặc định: toàn clip)",
    )
    return ap


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = _build_parser().parse_args()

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

    from imageguard.evaluation.neural_swap import gfpgan_available, neural_swap_error
    from imageguard.evaluation.video_deepfake_demo import (
        run_video_deepfake_control,
    )

    engine = (
        "neural"
        if args.neural
        else (
            ("neural" if neural_swap_error() is None else "poisson")
            if args.engine == "auto"
            else args.engine
        )
    )
    enhance_flag = bool(args.enhance) and engine == "neural" and gfpgan_available()
    lossless_flag = (
        (engine == "neural" or args.video.suffix.lower() == ".mkv")
        if args.lossless is None
        else bool(args.lossless)
    )
    out_dir = args.out or (data_root() / "video_demo")
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    print(f"Video    : {args.video.name}")
    print(f"Mặt nguồn: {source_path.name}")
    print(f"Engine   : {engine} (goal={args.swap_goal}, boost={args.boost})")
    print(f"Evidence : {out_dir}")
    print("Đang chạy đối chứng (quét gốc → ghép mặt từng khung → quét deepfake)…")

    def _progress(frac: float, stage: str) -> None:
        print(f"  [{frac * 100:5.1f}%] {stage}")

    try:
        payload = run_video_deepfake_control(
            args.video,
            out_dir,
            source_bgr=_load_face(source_path),
            methods=methods,
            max_frames=args.max_frames,
            engine=engine,
            swap_goal=args.swap_goal,
            boost=args.boost,
            enhance=enhance_flag,
            lossless=lossless_flag,
            max_synth_frames=args.max_synth_frames,
            progress_cb=_progress,
        )
    except ValueError as exc:
        print(f"LỖI: {exc}")
        return 1

    _print_video_summary(payload, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
