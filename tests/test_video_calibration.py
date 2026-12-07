"""Tests hiệu chuẩn video deepfake: Youden threshold, override config, sharpness."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.core.config import clone_with_overrides, load_thresholds

_SCRIPT = Path("scripts/calibrate_video_deepfake.py")


def _load_calib_module():
    if not _SCRIPT.is_file():
        pytest.skip("thiếu scripts/calibrate_video_deepfake.py")
    spec = importlib.util.spec_from_file_location("calib_video", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["calib_video"] = module
    spec.loader.exec_module(module)
    return module


def test_best_threshold_perfect_separation() -> None:
    module = _load_calib_module()
    scores = [0.1, 0.2, 0.75, 0.8, 0.95]
    labels = [False, False, True, True, True]
    best = module.best_threshold(scores, labels)
    assert best is not None
    assert best["threshold"] == 0.75
    assert best["tpr"] == 1.0 and best["fpr"] == 0.0
    assert best["youden_j"] == 1.0
    assert best["balanced_accuracy"] == 1.0


def test_best_threshold_respects_ties_and_missing_class() -> None:
    module = _load_calib_module()
    # hai ngưỡng cho cùng J → chọn ngưỡng cao hơn (bảo thủ)
    scores = [0.2, 0.2, 0.6, 0.6]
    labels = [False, True, False, True]
    best = module.best_threshold(scores, labels)
    assert best is not None and best["threshold"] == 0.6
    # thiếu lớp → None
    assert module.best_threshold([0.1, 0.2], [True, True]) is None
    assert module.best_threshold([], []) is None


def test_build_overrides_clamps_declared_range() -> None:
    module = _load_calib_module()
    detectors = {
        "deepfake_ml": {"best_threshold": {"threshold": 0.2}, "auc_frame_level": 0.8},
        "deepfake_screen": {"best_threshold": {"threshold": 1.2}, "auc_frame_level": 0.75},
        "deepfake_cues": {"best_threshold": None, "auc_frame_level": 0.7},
    }
    overrides = module.build_overrides(detectors)
    # ngoài range → KHÔNG áp (thà bỏ còn hơn clamp sai bằng chứng)
    assert overrides == {}


def test_build_overrides_skips_low_auc_detector() -> None:
    """AUC < 0.6 → ngưỡng Youden là nhiễu, không đề xuất override."""
    module = _load_calib_module()
    detectors = {
        "deepfake_screen": {
            "best_threshold": {"threshold": 0.0003}, "auc_frame_level": 0.52,
        },
        "deepfake_ml": None,
    }
    detectors = {k: v for k, v in detectors.items() if v is not None}
    assert module.build_overrides(detectors) == {}
    detectors["deepfake_ml"] = {
        "best_threshold": {"threshold": 0.3466}, "auc_frame_level": 0.8151,
    }
    overrides = module.build_overrides(detectors)
    assert set(overrides) == {"deepfake_ml"}
    assert overrides["deepfake_ml"]["fake_thresh"] == 0.3466


def test_build_overrides_maps_screen_coc_effort_and_enforces_ranges() -> None:
    module = _load_calib_module()
    assert "deepfake_effort" in module.CALIBRATION_METHODS
    cfg = load_thresholds()
    detectors = {
        # deepfake_screen_coc.fake_thresh range is [0.5, 1.0] -> 0.45 must be skipped
        "deepfake_screen": {"best_threshold": {"threshold": 0.45}, "auc_frame_level": 0.9},
        # deepfake_effort.fake_thresh range is [0.5, 0.98] -> 0.99 must be skipped
        "deepfake_effort": {"best_threshold": {"threshold": 0.99}, "auc_frame_level": 0.9},
    }
    assert module.build_overrides(detectors, cfg=cfg) == {}

    detectors_ok = {
        "deepfake_screen": {"best_threshold": {"threshold": 0.65}, "auc_frame_level": 0.88},
        "deepfake_effort": {"best_threshold": {"threshold": 0.55}, "auc_frame_level": 0.92},
    }
    overrides = module.build_overrides(detectors_ok, cfg=cfg)
    assert set(overrides) == {"deepfake_screen_coc", "deepfake_effort"}
    cloned = clone_with_overrides(cfg, overrides)
    assert cloned.value("deepfake_screen_coc", "fake_thresh") == 0.65
    assert cloned.value("deepfake_effort", "fake_thresh") == 0.55
    assert cloned.value("deepfake_effort", "real_thresh") == 0.25


def test_clone_with_overrides_isolates_changes() -> None:
    cfg = load_thresholds()
    before = cfg.value("deepfake_ml", "fake_thresh")
    before_hash = cfg.snapshot_hash()
    cloned = clone_with_overrides(cfg, {"deepfake_ml": {"fake_thresh": 0.55}})
    assert cloned.value("deepfake_ml", "fake_thresh") == 0.55
    assert cfg.value("deepfake_ml", "fake_thresh") == before
    assert cloned.snapshot_hash() != before_hash
    # section/key lạ bị bỏ qua an toàn
    cloned2 = clone_with_overrides(cfg, {"khong_co": {"x": 1}, "deepfake_ml": {"la": 2}})
    assert cloned2.value("deepfake_ml", "fake_thresh") == before


def test_pair_collectors_label_by_filename(tmp_path: Path) -> None:
    module = _load_calib_module()
    sdfvd = tmp_path / "samples"
    sdfvd.mkdir()
    for name in ("sdfvd_real_v13.mp4", "sdfvd_fake_vs13.mp4"):
        (sdfvd / name).write_bytes(b"x")
    pairs = module._pairs_from_sdfvd(sdfvd)
    labels = {p.name: is_fake for p, is_fake in pairs}
    assert labels == {"sdfvd_real_v13.mp4": False, "sdfvd_fake_vs13.mp4": True}

    clips = tmp_path / "clips"
    (clips / "dev0_video").mkdir(parents=True)
    (clips / "dev0_recorded.mp4").write_bytes(b"x")
    (clips / "dev0_video" / "dev0_recorded_deepfake.mp4").write_bytes(b"x")
    pairs2 = module._pairs_from_recorded(clips)
    labels2 = {p.name: is_fake for p, is_fake in clips and pairs2}
    assert labels2["dev0_recorded.mp4"] is False
    assert labels2["dev0_recorded_deepfake.mp4"] is True


def _write_sharp_blur_video(path: Path, frames: int = 10) -> Path:
    rng = np.random.default_rng(3)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    if not writer.isOpened():
        pytest.skip("codec mp4v không khả dụng")
    for i in range(frames):
        if i % 2 == 0:
            img = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)  # nét
        else:
            img = np.full((120, 160, 3), 120, np.uint8)  # mờ (near-flat)
            img = cv2.GaussianBlur(img, (0, 0), 9.0)
        writer.write(img)
    writer.release()
    return path


def test_scan_sharpness_field_and_retry_limitation(tmp_path: Path) -> None:
    from imageguard.core.config import clone_with_overrides, load_thresholds
    from imageguard.forensics.video import VideoDeepfakeScanner

    video = _write_sharp_blur_video(tmp_path / "sharp_blur.mp4")
    cfg = clone_with_overrides(load_thresholds(), {
        "video_scan": {"min_sharpness": 50.0, "sharpness_retries": 3},
    })
    scanner = VideoDeepfakeScanner(cfg)
    result = scanner.scan(video, methods=["deepfake"], max_frames=6)
    assert not hasattr(result, "code")
    assert result.sampled_frames >= 3
    for fr in result.frame_results:
        assert "sharpness" in fr.to_dict()
    # khung mờ ở CUỐI video không có khung kế thay thế → phải ghi limitation
    assert any("còn mờ" in lim for lim in result.limitations)


def test_scan_frame_index_matches_decoded_frame(tmp_path: Path) -> None:
    """Regression: con trỏ khung không được lệch — sha256 phải khớp khung đúng index."""
    import hashlib

    video = _write_sharp_blur_video(tmp_path / "index_check.mp4", frames=8)
    from imageguard.core.config import clone_with_overrides, load_thresholds
    from imageguard.forensics.video import VideoDeepfakeScanner

    cfg = clone_with_overrides(load_thresholds(), {
        "video_scan": {"min_sharpness": 0.0},  # tắt retry để index giữ nguyên
    })
    result = VideoDeepfakeScanner(cfg).scan(video, methods=["deepfake"], max_frames=8)
    assert not hasattr(result, "code")

    cap = cv2.VideoCapture(str(video))
    decoded = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        decoded.append(frame)
    cap.release()
    assert len(decoded) == 8
    for fr in result.frame_results:
        digest = hashlib.sha256(np.ascontiguousarray(decoded[fr.frame_index])).hexdigest()
        assert fr.frame_sha256 == digest, (
            f"khung {fr.frame_index} bị lệch con trỏ đọc"
        )
