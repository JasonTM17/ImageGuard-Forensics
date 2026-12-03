"""Xuất Plate 3 cột CFA/SRM và Plate Đa Camera từ ảnh camera đã có."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np

from imageguard.core.config import load_thresholds
from imageguard.evaluation.face_swap_demo import render_before_after_comparison_plate
from imageguard.forensics.ml.deepfake_physics import analyze_face_physics_native
from imageguard.forensics.ml.face_detect import detect_primary_face_details
from imageguard.forensics.ml.multi_camera_forensics import (
    analyze_dual_camera_pair,
    render_multicam_verification_plate,
)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "report" / "figures" / "v2"
BACKUP = ROOT / "demo_backup"
ORIG = ROOT / "data" / "camera_demo" / "dev0" / "camera_orig_f00.png"
FAKE = ROOT / "data" / "camera_demo" / "dev0" / "camera_deepfake_f00.png"
RIGHT = ROOT / "data" / "camera_demo" / "dev1" / "camera_deepfake_f00.png"
CLIP = ROOT / "data" / "camera_demo" / "dev0_recorded.mp4"


def _read(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def _write(path: Path, bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError(path.name)
    path.write_bytes(buf.tobytes())


def _verdict_text(measured: dict | None) -> str:
    if measured is None:
        return "Không đo được mặt"
    verdict = measured["verdict"]
    value = verdict.value if hasattr(verdict, "value") else str(verdict)
    return f"Physics {measured['score']:.3f} · {value}".replace(".", ",")


def export_three_column(cfg) -> Path:
    orig = _read(ORIG)
    fake = _read(FAKE)
    found = detect_primary_face_details(fake)
    heat = None
    fake_measured = None
    orig_measured = None
    if found is not None:
        bbox, _conf, pts = found
        fake_measured = analyze_face_physics_native(fake, bbox, pts, cfg)
        if fake_measured is not None:
            heat = fake_measured.get("heatmap_local")
    found_orig = detect_primary_face_details(orig)
    if found_orig is not None:
        bbox, _conf, pts = found_orig
        orig_measured = analyze_face_physics_native(orig, bbox, pts, cfg)
    plate = render_before_after_comparison_plate(
        orig,
        fake,
        [_verdict_text(orig_measured)],
        [_verdict_text(fake_measured)],
        heatmap=heat if isinstance(heat, np.ndarray) else None,
        title="ImageGuard — Plate 3 cột: gốc | gắn mặt | CFA/SRM",
    )
    dest = FIG / "fig_24_plate_3cot_cfa_srm.png"
    _write(dest, plate)
    return dest


def export_multicam(cfg) -> Path:
    left = _read(ORIG)
    right = _read(RIGHT)
    analysis = analyze_dual_camera_pair(
        left,
        right,
        cfg,
        left_label="Webcam dev0 gốc",
        right_label="USB dev1 đã gắn mặt",
    )
    plate = render_multicam_verification_plate(
        left,
        right,
        analysis,
        title="ImageGuard — Plate Đa Camera (ArcFace + 68 điểm 2DFAN-4)",
    )
    dest = FIG / "fig_25_plate_da_camera.png"
    _write(dest, plate)
    return dest


def export_backup_clip() -> Path:
    """Phát 12 khung thật của dev0 thành clip 4 giây (3 fps)."""
    BACKUP.mkdir(parents=True, exist_ok=True)
    dest = BACKUP / "clip_goc_4s.mp4"
    capture = cv2.VideoCapture(str(CLIP))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise RuntimeError("Clip gốc không có khung hình")
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(dest),
        cv2.VideoWriter_fourcc(*"mp4v"),
        3.0,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError("Không mở được VideoWriter")
    for frame in frames:
        writer.write(frame)
    writer.release()
    return dest


def main() -> None:
    cfg = load_thresholds()
    three = export_three_column(cfg)
    multi = export_multicam(cfg)
    clip = export_backup_clip()
    shutil.copyfile(three, BACKUP / three.name)
    shutil.copyfile(multi, BACKUP / multi.name)
    note = BACKUP / "README.md"
    note.write_text(
        "\n".join(
            [
                "# Gói dự phòng sân khấu",
                "",
                "- `clip_goc_4s.mp4`: 12 khung thật từ `data/camera_demo/dev0_recorded.mp4`, phát ở 3 fps nên dài 4 giây.",
                f"- `{three.name}`: Plate 3 cột dựng từ khung webcam gốc và khung đã gắn mặt, heatmap CFA/SRM của pipeline.",
                f"- `{multi.name}`: Plate đa camera, webcam gốc đối chiếu USB đã gắn mặt.",
                "",
                "Dùng khi hội trường ngược sáng hoặc cáp USB lỏng. Không thay cho lượt F5/F10 chạy trực tiếp nếu camera lên hình.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(three)
    print(multi)
    print(clip)


if __name__ == "__main__":
    main()
