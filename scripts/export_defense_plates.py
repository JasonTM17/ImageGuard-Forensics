"""Xuất Plate 3 cột CFA/SRM và Plate Đa Camera từ ảnh camera sạch + pipeline hiện tại."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np

from imageguard.core.config import load_thresholds
from imageguard.core.models import ImageDocument
from imageguard.evaluation.face_swap_demo import render_before_after_comparison_plate
from imageguard.evaluation.swap_goals import build_swapper, compute_facefit_metrics
from imageguard.forensics.ml.deepfake_ensemble import DeepfakeEnsemble
from imageguard.forensics.ml.deepfake_physics import DeepfakePhysics
from imageguard.forensics.ml.multi_camera_forensics import (
    analyze_dual_camera_pair,
    render_multicam_verification_plate,
)
from imageguard.ui.strings import VERDICT_LABEL

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "report" / "figures" / "v2"
BACKUP = ROOT / "demo_backup"
ORIG_PREF = ROOT / "data" / "captures" / "camera_dev0_20261124T133733Z_bd08a084.png"
ORIG_FALLBACK = ROOT / "data" / "camera_demo" / "dev0" / "camera_orig_f00.png"
RIGHT_ORIG = ROOT / "data" / "camera_demo" / "dev1" / "camera_orig_f00.png"
DONOR = ROOT / "data" / "deepfake-coc-pilot" / "case-04.png"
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


def _doc(bgr: np.ndarray, name: str) -> ImageDocument:
    return ImageDocument(
        array=bgr,
        width=bgr.shape[1],
        height=bgr.shape[0],
        channels=3 if bgr.ndim == 3 else 1,
        image_format="PNG",
        sha256="0" * 64,
        file_bytes=int(bgr.nbytes),
        file_name=name,
        exif={},
    )


def _fmt_verdict(res) -> str:
    val = res.verdict.value if hasattr(res.verdict, "value") else str(res.verdict)
    return VERDICT_LABEL.get(val, val)


def _fmt_score(val: float | None) -> str:
    return "—" if val is None else f"{val:.3f}".replace(".", ",")


def _orig_dev0_path() -> Path:
    return ORIG_PREF if ORIG_PREF.is_file() else ORIG_FALLBACK


def export_three_column(cfg) -> tuple[Path, dict]:
    orig = _read(_orig_dev0_path())
    donor = _read(DONOR)
    swapper, boost = build_swapper("identity")
    prepared = swapper.prepare_source(donor)
    fake, meta = swapper.swap(orig, prepared, boost=boost, enhance=False)
    fit = compute_facefit_metrics(fake, donor, orig, swap_meta=meta)

    physics = DeepfakePhysics()
    ensemble = DeepfakeEnsemble()
    r_o_ph = physics.analyze(_doc(orig, "dev0_orig.png"), cfg)
    r_f_ph = physics.analyze(_doc(fake, "dev0_fake.png"), cfg)
    r_o_en = ensemble.analyze(_doc(orig, "dev0_orig.png"), cfg)
    r_f_en = ensemble.analyze(_doc(fake, "dev0_fake.png"), cfg)

    plate = render_before_after_comparison_plate(
        orig,
        fake,
        [
            f"Dấu hiệu: {_fmt_verdict(r_o_en)}",
            f"Physics CFA/SRM: {_fmt_score(r_o_ph.score)}",
            f"Ensemble: {_fmt_score(r_o_en.score)}",
        ],
        [
            f"Dấu hiệu: {_fmt_verdict(r_f_en)}",
            f"Physics CFA/SRM: {_fmt_score(r_f_ph.score)}",
            f"Ensemble: {_fmt_score(r_f_en.score)}",
        ],
        swapped_mask=r_f_ph.mask,
        donor_bgr=donor,
        heatmap=r_f_ph.heatmap,
        fit_metrics=fit,
        metric_bars=[
            ("Physics CFA/SRM", r_o_ph.score, r_f_ph.score),
            ("Ensemble", r_o_en.score, r_f_en.score),
        ],
        title="ImageGuard — Plate 3 cột: gốc | gắn mặt InSwapper-128 | CFA/SRM",
    )
    dest = FIG / "fig_24_plate_3cot_cfa_srm.png"
    _write(dest, plate)
    summary = {
        "fit": fit,
        "orig_physics": r_o_ph.score,
        "fake_physics": r_f_ph.score,
        "orig_ensemble": r_o_en.score,
        "fake_ensemble": r_f_en.score,
        "fake_verdict": r_f_en.verdict.value,
    }
    return dest, summary


def export_multicam(cfg) -> tuple[Path, dict]:
    left = _read(_orig_dev0_path())
    right_real = _read(RIGHT_ORIG)
    donor = _read(DONOR)
    swapper, boost = build_swapper("identity")
    prepared = swapper.prepare_source(donor)
    right_fake, _meta = swapper.swap(right_real, prepared, boost=boost, enhance=False)

    analysis = analyze_dual_camera_pair(
        left,
        right_fake,
        cfg,
        left_label="Webcam dev0 (Thật)",
        right_label="USB dev1 (Deepfake)",
    )
    plate = render_multicam_verification_plate(
        left,
        right_fake,
        analysis,
        title="ImageGuard — Plate Đa Camera (ArcFace + 68 điểm 2DFAN-4)",
    )
    dest = FIG / "fig_25_plate_da_camera.png"
    _write(dest, plate)
    return dest, analysis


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
    three, s3 = export_three_column(cfg)
    multi, sm = export_multicam(cfg)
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
                f"- `{three.name}`: Plate 3 cột dựng từ khung webcam gốc và khung đã gắn mặt InSwapper-128 (giữ gọng kính BiSeNet), kèm heatmap CFA/SRM đầy đủ của pipeline.",
                f"- `{multi.name}`: Plate đa camera (Webcam dev0 thật đối chiếu USB dev1 gắn mặt InSwapper-128), ArcFace + 68 điểm 2DFAN-4.",
                "",
                "Dùng khi hội trường ngược sáng hoặc cáp USB lỏng. Không thay cho lượt F5/F10 chạy trực tiếp nếu camera lên hình.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(
        three,
        "-> physics:",
        s3["orig_physics"],
        "->",
        s3["fake_physics"],
        "fit:",
        s3["fit"],
    )
    print(multi, "-> cos_id:", sm.get("cos_id"), "suspect:", sm.get("suspect_camera"))
    print(clip)


if __name__ == "__main__":
    main()
