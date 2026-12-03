"""Tests đối chứng khép kín cấp video (synthesize + control evidence pack).

Skip theo pattern ``test_face_swap_demo``: cần YuNet ONNX và ảnh mẫu
camera/CoC trên máy (data/ là gitignored — máy CI trống sẽ skip, không fake).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.evaluation.face_swap_demo import default_demo_face_paths
from imageguard.forensics.ml.face_detect import yunet_integrity_error


def _need_demo_assets() -> tuple[Path, Path]:
    if yunet_integrity_error() is not None:
        pytest.skip("Thiếu mô hình YuNet ONNX")
    target, source = default_demo_face_paths(Path("data"))
    if target is None or source is None:
        pytest.skip("Thiếu ảnh mẫu camera/CoC để test đối chứng video")
    return target, source


@pytest.fixture()
def short_face_video(tmp_path: Path) -> Path:
    """Video 8 khung từ ảnh webcam thật (mỗi khung có mặt người)."""
    target, _source = _need_demo_assets()
    img = cv2.imread(str(target))
    assert img is not None
    h, w = img.shape[:2]
    out = tmp_path / "short_face.mp4"
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 8.0, (w, h))
    if not writer.isOpened():
        pytest.skip("codec mp4v không khả dụng")
    for _ in range(8):
        writer.write(img)
    writer.release()
    return out


def test_synthesize_face_swap_video_swaps_every_face_frame(
    short_face_video: Path,
    tmp_path: Path,
) -> None:
    from imageguard.evaluation.video_deepfake_demo import synthesize_face_swap_video

    _target, source = _need_demo_assets()
    source_bgr = cv2.imread(str(source))
    assert source_bgr is not None
    out = tmp_path / "swapped.mp4"

    stats = synthesize_face_swap_video(
        short_face_video,
        out,
        source_bgr,
        smooth_skin=True,
    )
    assert stats["frames_total"] == 8
    assert stats["frames_swapped"] == 8
    assert stats["sample_orig"] is not None
    assert stats["sample_swapped"] is not None
    assert not np.array_equal(stats["sample_orig"], stats["sample_swapped"])
    assert out.is_file() and out.stat().st_size > 0

    # video ra phải đọc lại được và giữ đúng số khung
    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened()
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    assert count == 8


def test_run_control_produces_evidence_pack(
    short_face_video: Path,
    tmp_path: Path,
) -> None:
    from imageguard.evaluation.video_deepfake_demo import run_video_deepfake_control

    _target, source = _need_demo_assets()
    source_bgr = cv2.imread(str(source))
    out_dir = tmp_path / "evidence"

    payload = run_video_deepfake_control(
        short_face_video,
        out_dir,
        source_bgr=source_bgr,
        methods=["deepfake", "deepfake_ml"],
        max_frames=4,
    )

    assert payload["kind"] == "video_deepfake_control"
    assert len(payload["legs"]) == 2
    clean, fake = payload["legs"]
    assert clean["label"] == "goc" and fake["label"] == "deepfake"
    assert payload["synth"]["frames_swapped"] >= 1
    assert "disclaimer" in payload

    # evidence pack đầy đủ
    assert (out_dir / "short_face_control.json").is_file()
    md = out_dir / "short_face_control.md"
    assert md.is_file()
    md_text = md.read_text(encoding="utf-8")
    assert "Đối chứng khép kín" in md_text
    assert "deepfake_ml" in md_text
    assert (out_dir / "short_face_control_plate.png").is_file()
    assert (out_dir / "short_face_deepfake.mp4").is_file()

    # JSON parse lại được và khớp payload
    reloaded = json.loads(
        (out_dir / "short_face_control.json").read_text(encoding="utf-8")
    )
    assert reloaded["legs"][1]["label"] == "deepfake"
    assert reloaded["evidence_files"]["plate"] == "short_face_control_plate.png"


def test_run_control_rejects_missing_video(tmp_path: Path) -> None:
    from imageguard.evaluation.video_deepfake_demo import run_video_deepfake_control

    blank = np.zeros((64, 64, 3), np.uint8)
    with pytest.raises(ValueError, match="tồn tại"):
        run_video_deepfake_control(
            tmp_path / "nope.mp4",
            tmp_path / "out",
            source_bgr=blank,
        )


def test_markdown_report_has_both_legs_and_limits(
    short_face_video: Path,
    tmp_path: Path,
) -> None:
    from imageguard.evaluation.video_deepfake_demo import run_video_deepfake_control

    _target, source = _need_demo_assets()
    source_bgr = cv2.imread(str(source))
    payload = run_video_deepfake_control(
        short_face_video,
        tmp_path / "ev2",
        source_bgr=source_bgr,
        methods=["deepfake"],
        max_frames=3,
    )
    md_text = (tmp_path / "ev2" / "short_face_control.md").read_text(encoding="utf-8")
    assert "| goc |" in md_text and "| deepfake |" in md_text
    assert "Giới hạn" in md_text and "không overclaim" in md_text
    assert payload["evidence_files"]["fake_video"].endswith(".mp4")
