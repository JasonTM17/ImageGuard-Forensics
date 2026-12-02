"""Tests VideoDeepfakeScanner — quét deepfake từng khung trên file video.

Video test được sinh bằng ``cv2.VideoWriter`` (mp4v); nếu build OpenCV
không có codec thì cả module skip — không fake kết quả.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.core.config import load_thresholds
from imageguard.core.enums import Verdict
from imageguard.core.errors import ErrorResult
from imageguard.forensics.video import (
    VideoDeepfakeScanner,
    video_scan_report_to_dict,
)
from imageguard.forensics.video.scan import _frame_indices

pytestmark = pytest.mark.filterwarnings("ignore:.*:DeprecationWarning")


def _make_video(path: Path, frames: int = 12, w: int = 320, h: int = 240,
                fps: float = 12.0, with_face: bool = True) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        pytest.skip("codec mp4v không khả dụng trên build OpenCV này")
    rng = np.random.default_rng(9)
    for i in range(frames):
        frame = np.zeros((h, w, 3), np.uint8)
        frame[..., 0] = 50
        frame[..., 1] = 70
        frame[..., 2] = 90
        if with_face:
            cx = int(w // 2 + (w // 6) * np.sin(2 * np.pi * i / max(frames, 1)))
            cv2.ellipse(frame, (cx, h // 2), (56, 72), 0, 0, 360, (150, 170, 210), -1)
        frame = np.clip(
            frame.astype(np.int16) + rng.normal(0, 6, (h, w, 3)), 0, 255
        ).astype(np.uint8)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture()
def face_video(tmp_path: Path) -> Path:
    return _make_video(tmp_path / "face_video.mp4")


@pytest.fixture()
def scanner() -> VideoDeepfakeScanner:
    return VideoDeepfakeScanner(load_thresholds())


def test_frame_indices_math() -> None:
    # tổng ≤ max → quét mọi khung
    assert _frame_indices(5, 48) == [0, 1, 2, 3, 4]
    # chia đều: luôn có đầu & cuối, duy nhất, tăng dần
    idx = _frame_indices(96, 8)
    assert idx[0] == 0 and idx[-1] == 95
    assert idx == sorted(set(idx)) and len(idx) == 8
    # trần cap
    assert len(_frame_indices(10_000, 100_000)) == 600
    assert _frame_indices(0, 8) == []


def test_scan_returns_report_structure(scanner: VideoDeepfakeScanner,
                                       face_video: Path) -> None:
    result = scanner.scan(face_video, methods=["deepfake"], max_frames=6)
    assert not isinstance(result, ErrorResult)
    assert 1 <= result.sampled_frames <= 6
    assert result.total_frames == 12
    assert result.fps == pytest.approx(12.0)
    assert result.duration_s == pytest.approx(1.0, rel=0.05)
    assert result.overall_screening in {
        Verdict.NO_INDICATION, Verdict.INCONCLUSIVE, Verdict.SUSPICIOUS_INDICATION,
        Verdict.NOT_APPLICABLE,
    }
    for fr in result.frame_results:
        assert fr.frame_index >= 0
        assert fr.timestamp_s >= 0.0
        assert len(fr.frame_sha256) == 64
        for o in fr.outcomes:
            assert o.verdict in set(Verdict)
        # method AUX cues không bao giờ đẩy SUSPICIOUS — cảnh báo chỉ đến từ
        # method kết luận; chọn riêng cues thì khung không có cảnh báo.
        if all(o.spec == "deepfake" for o in fr.outcomes):
            assert fr.warnings == []
    # mọi khung lấy mẫu đều chia đều thời lượng
    if result.sampled_frames >= 2:
        stamps = [fr.frame_index for fr in result.frame_results]
        assert stamps == sorted(stamps)


def test_scan_to_dict_serializable(scanner: VideoDeepfakeScanner,
                                   face_video: Path) -> None:
    result = scanner.scan(face_video, methods=["deepfake"], max_frames=4)
    assert not isinstance(result, ErrorResult)
    payload = video_scan_report_to_dict(result)
    text = json.dumps(payload, ensure_ascii=False)
    reloaded = json.loads(text)
    assert reloaded["kind"] == "video_deepfake_scan"
    assert reloaded["video_name"] == "face_video.mp4"
    assert len(reloaded["frame_results"]) == result.sampled_frames
    assert reloaded["overall_screening"] == result.overall_screening.value
    assert reloaded["suspicious_frames"] == len(result.suspicious_frame_indices)
    assert "disclaimer" in reloaded


def test_scan_all_frames_when_max_exceeds_total(scanner: VideoDeepfakeScanner,
                                                face_video: Path) -> None:
    result = scanner.scan(face_video, methods=["deepfake"], max_frames=100)
    assert not isinstance(result, ErrorResult)
    assert result.sampled_frames == 12
    assert [fr.frame_index for fr in result.frame_results] == list(range(12))


def test_scan_missing_file_is_path_invalid(scanner: VideoDeepfakeScanner,
                                            tmp_path: Path) -> None:
    result = scanner.scan(tmp_path / "nope.mp4", methods=["deepfake"])
    assert isinstance(result, ErrorResult)
    assert result.code.value == "PATH_INVALID"


def test_scan_rejects_unknown_and_duplicate_methods(scanner: VideoDeepfakeScanner,
                                                    face_video: Path) -> None:
    unknown = scanner.scan(face_video, methods=["deepfake", "khong_co_method"])
    assert isinstance(unknown, ErrorResult)
    assert unknown.code.value == "UNSUPPORTED_FORMAT"

    dup = scanner.scan(face_video, methods=["deepfake", "deepfake"])
    assert isinstance(dup, ErrorResult)
    assert dup.code.value == "UNSUPPORTED_FORMAT"

    empty = scanner.scan(face_video, methods=[])
    assert isinstance(empty, ErrorResult)
    assert empty.code.value == "UNSUPPORTED_FORMAT"


def test_scan_corrupt_file_is_decode_failed(scanner: VideoDeepfakeScanner,
                                            tmp_path: Path) -> None:
    bogus = tmp_path / "fake.mp4"
    bogus.write_bytes(b"not-a-video-at-all" * 64)
    result = scanner.scan(bogus, methods=["deepfake"])
    assert isinstance(result, ErrorResult)
    assert result.code.value == "DECODE_FAILED"


def test_scan_cancel_returns_partial_report(scanner: VideoDeepfakeScanner,
                                            face_video: Path) -> None:
    cancel = threading.Event()
    cancel.set()  # huỷ ngay trước khung đầu
    result = scanner.scan(face_video, methods=["deepfake"], max_frames=4,
                          cancel=cancel)
    assert not isinstance(result, ErrorResult)
    assert result.cancelled is True
    assert result.sampled_frames == 0
    assert result.overall_screening is Verdict.INCONCLUSIVE


def test_scan_frame_cb_receives_every_frame(scanner: VideoDeepfakeScanner,
                                            face_video: Path) -> None:
    seen: list[tuple[int, np.ndarray]] = []
    result = scanner.scan(
        face_video, methods=["deepfake"], max_frames=5,
        frame_cb=lambda fr, bgr: seen.append((fr.frame_index, bgr)),
    )
    assert not isinstance(result, ErrorResult)
    assert len(seen) == result.sampled_frames
    for _idx, bgr in seen:
        assert isinstance(bgr, np.ndarray) and bgr.size > 0


def test_scan_no_face_video_not_applicable_or_notes(scanner: VideoDeepfakeScanner,
                                                    tmp_path: Path) -> None:
    plain = _make_video(tmp_path / "plain.mp4", frames=6, with_face=False)
    result = scanner.scan(plain, methods=["deepfake"], max_frames=6)
    assert not isinstance(result, ErrorResult)
    # khong co mat: hoac NOT_APPLICABLE, hoac INCONCLUSIVE kem limitation
    if result.overall_screening is Verdict.NOT_APPLICABLE:
        assert result.face_coverage == 0.0
    else:
        assert result.overall_screening is Verdict.INCONCLUSIVE


def test_per_method_summary_shape(scanner: VideoDeepfakeScanner,
                                  face_video: Path) -> None:
    result = scanner.scan(face_video, methods=["deepfake"], max_frames=4)
    assert not isinstance(result, ErrorResult)
    summary = result.per_method_summary()
    assert "deepfake" in summary
    entry = summary["deepfake"]
    assert entry["n"] == result.sampled_frames
    assert entry["scored"] <= entry["n"]
    assert set(entry) >= {
        "n", "scored", "max_score", "mean_score",
        "suspicious_frames", "inconclusive_frames", "errors",
    }
