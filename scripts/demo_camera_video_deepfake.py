"""Quay đoạn video từ camera → gắn Deepfake AI lên TỪNG khung → model quét lại.

Kịch bản (một lệnh, đúng yêu cầu demo "quay đoạn gắn deepfake rồi nhận diện"):
  1. Quay ``--record-seconds`` giây từ mỗi camera (webcam + USB…) ra MP4.
  2. Với từng clip: quét bản gốc → tổng hợp bản gắn mặt Deepfake từng khung
     (YuNet + CIELab + Poisson) → quét lại bản deepfake.
  3. In bảng phát hiện từng camera + ghi evidence pack
     (JSON/Markdown/plate + 2 video) vào ``data/camera_demo/dev<idx>_video/``.

Ví dụ (PowerShell):
  .\\.venv\\Scripts\\python.exe scripts\\demo_camera_video_deepfake.py `
    --camera 0 1 --record-seconds 6 --fps 15 --max-frames 12

Mẹo trước khi chạy: ngồi thẳng trước từng camera ~3 giây, ánh sáng đủ;
USB camera tối quá thì bật thêm đèn để YuNet bám mặt ổn định.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from imageguard import __version__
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


def _first_face_frame(clip: Path, max_probe: int = 10) -> np.ndarray:
    """Khung đầu tiên (trong tối đa ``max_probe``) có mặt dùng được làm nguồn."""
    from imageguard.evaluation.face_swap_demo import prepare_source_face

    cap = cv2.VideoCapture(str(clip))
    try:
        for _ in range(max_probe):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            try:
                prepare_source_face(frame, label="self-face")
            except ValueError:
                continue
            return frame
    finally:
        cap.release()
    raise SystemExit(
        "Clip không có khung nào bám được mặt để làm self-face — "
        "quay lại gần camera hơn hoặc bỏ --self-face."
    )


def _run_device_video_leg(
    idx: int,
    out_root: Path,
    args: argparse.Namespace,
    source_bgr,
    methods: list[str],
    engine: str,
    enhance_flag: bool,
    lossless_flag: bool,
) -> dict:
    """Quay clip trên camera ``idx`` và chạy đối chứng video gốc vs deepfake."""
    from imageguard.evaluation.video_deepfake_demo import run_video_deepfake_control
    from imageguard.ingest.camera import record_device_video

    print(f"=== Camera {idx} ===")
    clip = out_root / f"dev{idx}_recorded{'.mkv' if lossless_flag else '.mp4'}"
    try:
        print(
            f"  [1/3] Quay {args.record_seconds}s → {clip.name} "
            "(ngồi thẳng trước camera)…"
        )
        clip = record_device_video(
            idx,
            clip,
            duration_s=args.record_seconds,
            fps=args.fps,
            lossless=lossless_flag,
        )
    except (RuntimeError, ValueError, TypeError) as exc:
        print(f"  LỖI quay: {exc}")
        return {"device_index": idx, "status": "record_error", "message": str(exc)}
    try:
        face_source = _first_face_frame(clip) if args.self_face else source_bgr
        print(
            "  [2/3] Quét bản gốc + tổng hợp gắn Deepfake từng khung "
            "+ quét lại bản deepfake…"
        )
        payload = run_video_deepfake_control(
            clip,
            out_root / f"dev{idx}_video",
            source_bgr=face_source,
            methods=methods,
            max_frames=args.max_frames,
            enhance_realism=args.realism,
            engine=engine,
            swap_goal=args.swap_goal,
            boost=args.boost,
            enhance=enhance_flag,
            lossless=lossless_flag,
        )
    except ValueError as exc:
        print(f"  LỖI đối chứng: {exc}")
        return {"device_index": idx, "status": "control_error", "message": str(exc)}

    clean, fake = payload["legs"]
    phys_clean = clean["mean_scores"].get("deepfake_physics")
    phys_fake = fake["mean_scores"].get("deepfake_physics")
    ml_clean = clean["mean_scores"].get("deepfake_ml")
    ml_fake = fake["mean_scores"].get("deepfake_ml")

    def _fmt(v: float | None) -> str:
        return "—" if v is None else f"{v:.3f}".replace(".", ",")

    pct_c = f"{100 * clean['suspicious_ratio']:.1f}%".replace(".", ",")
    pct_f = f"{100 * fake['suspicious_ratio']:.1f}%".replace(".", ",")
    print(
        f"  [3/3] KẾT QUẢ: gốc {clean['overall']} "
        f"({clean['suspicious_frames']}/{clean['sampled_frames']} = {pct_c}) · "
        f"deepfake {fake['overall']} "
        f"({fake['suspicious_frames']}/{fake['sampled_frames']} = {pct_f})"
    )
    print(
        f"        Physics CFA/SRM TB: gốc {_fmt(phys_clean)} → "
        f"deepfake {_fmt(phys_fake)} · "
        f"GenConViT TB: gốc {_fmt(ml_clean)} → deepfake {_fmt(ml_fake)}"
    )
    fit = payload.get("face_fit")
    if isinstance(fit, dict) and fit.get("cos_src") is not None:
        print(
            f"        Face-Fit ArcFace  : cos_src={_fmt(fit.get('cos_src'))} / "
            f"cos_tgt={_fmt(fit.get('cos_tgt'))} · drift={_fmt(fit.get('drift_px'))} px"
        )
    print()
    return {
        "device_index": idx,
        "status": "ok",
        "clip": clip.name,
        "evidence_dir": f"dev{idx}_video",
        "clean": {
            "overall": clean["overall"],
            "suspicious_frames": clean["suspicious_frames"],
            "sampled_frames": clean["sampled_frames"],
            "mean_scores": clean["mean_scores"],
        },
        "deepfake": {
            "overall": fake["overall"],
            "suspicious_frames": fake["suspicious_frames"],
            "sampled_frames": fake["sampled_frames"],
            "mean_scores": fake["mean_scores"],
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--camera",
        type=int,
        nargs="+",
        default=[0],
        help="device index các camera cần quay (mặc định 0)",
    )
    ap.add_argument(
        "--record-seconds",
        type=float,
        default=6.0,
        help="độ dài mỗi đoạn quay (mặc định 6 giây)",
    )
    ap.add_argument(
        "--fps", type=float, default=15.0, help="fps ghi video (mặc định 15)"
    )
    ap.add_argument(
        "--max-frames",
        type=int,
        default=12,
        help="số khung lấy mẫu khi quét (mặc định 12)",
    )
    ap.add_argument(
        "--source-face",
        type=Path,
        default=None,
        help="ảnh mặt nguồn (mặc định: CoC case-03)",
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
        help="bộ dò khi quét video (mặc định gồm deepfake_physics CFA/SRM/FFT)",
    )
    ap.add_argument(
        "--realism",
        action="store_true",
        help="chế độ khó: gắn mặt có khôi phục vi kết cấu + khớp "
        "hạt nhiễu cảm biến (khó phát hiện hơn)",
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
        "--boost",
        type=int,
        default=2,
        choices=(1, 2, 4),
        help="pixel-boost neural (2 = 256px mặc định cân bằng; 4 = 512px "
        "chất lượng cao nhất, chậm ~16x; 1 = 128px nhanh)",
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
        default=True,
        help="quay & xuất video FFV1 (.mkv) không nén mất mát để bảo toàn CFA/độ nét "
        "(dùng --no-lossless để xuất .mp4)",
    )
    ap.add_argument(
        "--self-face",
        action="store_true",
        help="dùng chính khung đầu của clip làm mặt nguồn (self-swap: "
        "cùng danh tính + cùng ánh sáng — kịch bản khó nhất)",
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
    lossless_flag = bool(args.lossless)
    out_root = args.out or (data_root() / "camera_demo")
    out_root.mkdir(parents=True, exist_ok=True)
    source_bgr = _load_face(source_path)
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    indices = sorted({int(i) for i in args.camera})

    print(
        f"Camera     : device {indices} · quay {args.record_seconds}s @ {args.fps}fps"
        + (" · LOSSLESS FFV1" if lossless_flag else " · MP4")
    )
    print(
        f"Mặt nguồn : {source_path.name}"
        + (" → SELF-FACE (khung đầu mỗi clip)" if args.self_face else "")
    )
    print(
        f"Chế độ     : {'KHÓ (realism)' if args.realism else 'chuẩn'}"
        + (
            " · engine NEURAL (full-face)"
            if engine == "neural"
            else " · engine Poisson"
        )
        + (" + GFPGAN 512px" if enhance_flag else "")
    )
    print(f"Evidence   : {out_root}")
    print()

    results = [
        _run_device_video_leg(
            idx,
            out_root,
            args,
            source_bgr,
            methods,
            engine,
            enhance_flag,
            lossless_flag,
        )
        for idx in indices
    ]

    ok = [r for r in results if r["status"] == "ok"]
    summary = {
        "kind": "camera_video_deepfake_control",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tool_version": __version__,
        "record_seconds": args.record_seconds,
        "fps": args.fps,
        "max_frames": args.max_frames,
        "source_face": source_path.name,
        "devices": results,
    }
    summary_path = out_root / "camera_video_control.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print("== TỔNG HỢP ==")
    for r in results:
        if r["status"] != "ok":
            print(f"  dev {r['device_index']}: LỖI — {r['message']}")
            continue
        c, f = r["clean"], r["deepfake"]
        print(
            f"  dev {r['device_index']}: gốc {c['suspicious_frames']}/"
            f"{c['sampled_frames']} → deepfake {f['suspicious_frames']}/"
            f"{f['sampled_frames']} khung nghi vấn"
        )
    print(f"  Evidence: {summary_path}")
    ext = ".mkv" if lossless_flag else ".mp4"
    print(
        f"  Video gốc: {out_root}\\dev<idx>_recorded{ext} · "
        f"Video gắn deepfake: dev<idx>_video\\<tên>_deepfake{ext}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
