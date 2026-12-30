"""Tests đối chứng Deepfake trực tiếp trên camera (camera_deepfake_demo).

Offline-safe: patch burst reader để dùng ảnh webcam thật trên đĩa thay vì
mở phần cứng; skip khi thiếu YuNet/GenConViNet hoặc ảnh mẫu (máy trống).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.core.enums import MethodName, Verdict
from imageguard.core.paths import data_root
from imageguard.evaluation.face_swap_demo import default_demo_face_paths
from imageguard.forensics.ml.deepfake_genconvit import (
    model_integrity_error as _genconvit_err,
)
from imageguard.forensics.ml.face_detect import yunet_integrity_error
from imageguard.ingest import camera as camera_mod


def _need_assets() -> tuple[list[np.ndarray], np.ndarray]:
    if yunet_integrity_error() is not None:
        pytest.skip("Thiếu mô hình YuNet ONNX")
    if _genconvit_err() is not None:
        pytest.skip("Thiếu model GenConViT để so điểm deepfake_ml")
    _target, source = default_demo_face_paths(Path("data"))
    if source is None:
        pytest.skip("Thiếu ảnh mặt nguồn mẫu (CoC case-03)")
    captures = sorted((data_root() / "captures").glob("camera_burst_dev0_f0*.png"))
    if len(captures) < 3:
        pytest.skip("Thiếu burst khung camera thật trên đĩa")
    frames = [cv2.imread(str(p)) for p in captures[:4]]
    assert all(f is not None for f in frames)
    source_bgr = cv2.imread(str(source))
    assert source_bgr is not None
    return frames, source_bgr


def test_cross_camera_keeps_single_rim_and_sharpens_soft_edge(monkeypatch) -> None:
    from types import SimpleNamespace

    from imageguard.evaluation import neural_swap, swap_goals
    from imageguard.evaluation.camera_deepfake_demo import (
        _synthesize_cross_camera_target,
    )

    frame = np.full((256, 256, 3), 155, np.uint8)
    frame[65:116, 170:174] = 25
    face = frame.copy()
    face[172:177, 95:160] = 85
    face = cv2.GaussianBlur(face, (7, 7), 1.4)
    rim = np.zeros(frame.shape[:2], np.float32)
    rim[65:116, 168:176] = 1
    pts = np.float32([[90, 90], [160, 90], [125, 125], [105, 170], [150, 170]])
    sw = neural_swap.NeuralFaceSwapper.__new__(neural_swap.NeuralFaceSwapper)
    sw.model = "inswapper"
    sw.video_color = SimpleNamespace(use_lut=lambda *_: False)
    monkeypatch.setattr(swap_goals, "build_swapper", lambda *a, **kw: (sw, 2))
    monkeypatch.setattr(sw, "prepare_source", lambda _: {"embedding": np.zeros(512)})
    monkeypatch.setattr(
        neural_swap, "detect_primary_face_details", lambda _: ((40, 35, 180, 190), 1, pts)
    )
    monkeypatch.setattr(sw, "_prepare_landmarks", lambda *_: (pts, None, False))
    monkeypatch.setattr(
        sw, "_run_generator",
        lambda *a, **kw: (face.copy(), frame, np.eye(2, 3), None, 256),
    )

    # Simulate a side pose where the second warp displaces the generated rim.
    def warp(crop, mask, landmarks, mat, size, enabled, **kw):
        if enabled:
            crop = np.roll(crop, 21, axis=1)
        return crop, mask, None, enabled

    monkeypatch.setattr(sw, "_apply_tps_alignment", warp)
    monkeypatch.setattr(
        sw, "_build_crop_blend_mask",
        lambda *_: (np.ones_like(rim), None, None, rim, True),
    )
    monkeypatch.setattr(neural_swap, "_match_pure_skin_lab", lambda f, *a, **kw: f)
    monkeypatch.setattr(neural_swap, "_match_local_shading", lambda f, *a, **kw: f)
    result, meta = _synthesize_cross_camera_target(
        frame, frame, engine="neural", swap_goal="identity", enhance=False
    )
    assert meta["glasses_rim_preserved"]
    assert result[80:105, 170:174].mean() < 60
    assert result[80:105, 191:195].mean() > 140
    assert result[172:177, 115:145].mean() < face[172:177, 115:145].mean()


def test_method_enum_mapping_is_complete() -> None:
    from imageguard.evaluation.camera_deepfake_demo import (
        _SPEC_BY_METHOD,
        _method_enum,
    )

    assert _method_enum("deepfake") is MethodName.DEEPFAKE_CUES
    assert _method_enum("deepfake_ml") is MethodName.DEEPFAKE_ML
    assert _method_enum("aigen_cues") is MethodName.AIGEN_CUES
    # mọi giá trị enum có mapping ngược về registry spec
    for spec, enum in (
        ("deepfake", "deepfake_cues"),
        ("deepfake_ml", "deepfake_ml"),
        ("deepfake_screen", "deepfake_screen_coc"),
        ("deepfake_physics", "deepfake_physics"),
        ("deepfake_multicam", "deepfake_multicam"),
        ("deepfake_ensemble", "deepfake_ensemble"),
        ("aigen_cues", "aigen_cues"),
    ):
        assert _SPEC_BY_METHOD[enum] == spec
    # spec lạ không crash — rơi về nhánh an toàn
    assert isinstance(_method_enum("khong_co"), MethodName)


def test_camera_control_full_run_offline(tmp_path: Path, monkeypatch) -> None:
    frames, source_bgr = _need_assets()

    def _fake_burst(device_index, _warmup, count, _interval):
        assert device_index == 0 and count == len(frames)
        return list(frames), [0.0] * len(frames)

    monkeypatch.setattr(
        camera_mod,
        "_read_spaced_frame_burst_from_device",
        _fake_burst,
    )
    from imageguard.evaluation.camera_deepfake_demo import (
        run_camera_deepfake_control,
    )

    payload = run_camera_deepfake_control(
        0,
        source_bgr,
        tmp_path / "ev",
        frame_count=len(frames),
        frame_interval_s=0.5,
        methods=["deepfake", "deepfake_ml"],
    )
    assert payload["kind"] == "camera_deepfake_control"
    assert len(payload["legs"]) == 2
    clean, fake = payload["legs"]
    assert clean["label"] == "goc" and fake["label"] == "deepfake"
    assert clean["frames"] == len(frames) and fake["frames"] >= 1
    assert "disclaimer" in payload

    # bộ dò phải phản ứng với kịch bản gắn mặt: điểm fake > điểm gốc
    assert fake["mean_scores"]["deepfake_ml"] > clean["mean_scores"]["deepfake_ml"]

    # evidence pack đầy đủ
    ev = tmp_path / "ev"
    assert (ev / "camera_control.json").is_file()
    assert (ev / "camera_control.md").is_file()
    assert (ev / "camera_control_plate.png").is_file()
    assert (ev / "camera_orig_f00.png").is_file()
    assert (ev / "camera_deepfake_f00.png").is_file()
    reloaded = json.loads((ev / "camera_control.json").read_text(encoding="utf-8"))
    assert reloaded["legs"][1]["label"] == "deepfake"
    assert reloaded["evidence_files"]["plate"] == "camera_control_plate.png"


# These failure paths stop before inference. Only the model readiness check is simulated.
def test_camera_control_camera_failure_is_value_error(
    tmp_path: Path,
    monkeypatch,
) -> None:
    monkeypatch.setattr("imageguard.evaluation.camera_deepfake_demo.yunet_integrity_error", lambda: None)

    def _boom(_idx, _warmup, _count, _interval):
        raise RuntimeError("camera bị chiếm dụng")

    monkeypatch.setattr(
        camera_mod,
        "_read_spaced_frame_burst_from_device",
        _boom,
    )
    from imageguard.evaluation.camera_deepfake_demo import (
        run_camera_deepfake_control,
    )

    blank = np.zeros((64, 64, 3), np.uint8)
    with pytest.raises(ValueError, match="camera 0 không chụp được"):
        run_camera_deepfake_control(
            0,
            blank,
            tmp_path,
            frame_count=2,
            frame_interval_s=0.5,
            methods=["deepfake"],
        )


def test_camera_control_validates_arguments(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("imageguard.evaluation.camera_deepfake_demo.yunet_integrity_error", lambda: None)

    def _no_call(*_a, **_k):  # pragma: no cover - không được gọi tới
        raise AssertionError("burst reader phải không bị gọi khi validate fail")

    monkeypatch.setattr(
        camera_mod,
        "_read_spaced_frame_burst_from_device",
        _no_call,
    )
    from imageguard.evaluation.camera_deepfake_demo import (
        run_camera_deepfake_control,
    )

    blank = np.zeros((64, 64, 3), np.uint8)
    with pytest.raises(ValueError, match="frame_count"):
        run_camera_deepfake_control(
            0,
            blank,
            tmp_path,
            frame_count=0,
            methods=["deepfake"],
        )
    with pytest.raises(ValueError, match="frame_interval_s"):
        run_camera_deepfake_control(
            0,
            blank,
            tmp_path,
            frame_count=2,
            frame_interval_s=0.0,
            methods=["deepfake"],
        )


def test_scan_frame_outcomes_no_face_returns_valid_verdicts() -> None:
    from imageguard.core.config import load_thresholds
    from imageguard.evaluation.camera_deepfake_demo import scan_frame_outcomes

    blank = np.full((240, 320, 3), 128, np.uint8)
    results = scan_frame_outcomes(blank, ["deepfake"], load_thresholds())
    assert len(results) == 1
    assert results[0].verdict in set(Verdict)
    # Ảnh phẳng không có mặt: cues không thể SUSPICIOUS (contract AUX)
    assert results[0].verdict is not Verdict.SUSPICIOUS_INDICATION


def test_multi_camera_control_runs_each_device_offline(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Đa camera: mỗi device một vòng đối chứng, evidence subdir riêng."""
    frames, source_bgr = _need_assets()

    def _fake_burst(_device_index, _warmup, _count, _interval):
        # hai thiết bị trả cùng burst: test chỉ cần tách evidence/subdir
        # theo device (đổi màu da kiểu đảo kênh làm cues đi nhánh chậm bất thường)
        return list(frames), [0.0] * len(frames)

    monkeypatch.setattr(
        camera_mod,
        "_read_spaced_frame_burst_from_device",
        _fake_burst,
    )
    from imageguard.evaluation.camera_deepfake_demo import (
        run_multi_camera_deepfake_control,
    )

    combined = run_multi_camera_deepfake_control(
        [0, 1],
        source_bgr,
        tmp_path / "multi",
        frame_count=len(frames),
        frame_interval_s=0.5,
        methods=["deepfake", "deepfake_ml"],
        source_face_label="case-03.png",
    )
    assert combined["kind"] == "camera_multi_deepfake_control"
    assert combined["source_face"] == "case-03.png"
    assert [d["device_index"] for d in combined["devices"]] == [0, 1]
    assert combined["failures"] == []
    for dev in combined["devices"]:
        sub = tmp_path / "multi" / f"dev{dev['device_index']}"
        assert (sub / "camera_control.json").is_file()
        assert (sub / "camera_control_plate.png").is_file()
        assert len(dev["legs"]) == 2
    assert (tmp_path / "multi" / "camera_multi_control.json").is_file()
    md_text = (tmp_path / "multi" / "camera_multi_control.md").read_text(
        encoding="utf-8"
    )
    assert "dev 0" in md_text and "dev 1" in md_text


def test_multi_camera_one_failure_does_not_stop_others(
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Camera USB bận: ghi failures, camera 0 vẫn chạy trọn vòng."""
    frames, source_bgr = _need_assets()

    def _fake_burst(device_index, _warmup, _count, _interval):
        if device_index == 1:
            raise RuntimeError("camera bị chiếm dụng")
        return list(frames), [0.0] * len(frames)

    monkeypatch.setattr(
        camera_mod,
        "_read_spaced_frame_burst_from_device",
        _fake_burst,
    )
    from imageguard.evaluation.camera_deepfake_demo import (
        run_multi_camera_deepfake_control,
    )

    combined = run_multi_camera_deepfake_control(
        [0, 1],
        source_bgr,
        tmp_path / "multi",
        frame_count=2,
        frame_interval_s=0.5,
        methods=["deepfake"],
    )
    assert [d["device_index"] for d in combined["devices"]] == [0]
    assert len(combined["failures"]) == 1
    assert combined["failures"][0]["device_index"] == 1
    assert "chiếm dụng" in combined["failures"][0]["message"]
    # camera tốt vẫn có đầy đủ evidence
    assert (tmp_path / "multi" / "dev0" / "camera_control.json").is_file()


def test_multi_camera_rejects_empty_and_duplicate_indices(
    tmp_path: Path,
) -> None:
    from imageguard.evaluation.camera_deepfake_demo import (
        run_multi_camera_deepfake_control,
    )

    blank = np.zeros((64, 64, 3), np.uint8)
    with pytest.raises(ValueError, match="rỗng"):
        run_multi_camera_deepfake_control([], blank, tmp_path)
    with pytest.raises(ValueError, match="trùng lặp"):
        run_multi_camera_deepfake_control([0, 0], blank, tmp_path)
    with pytest.raises(ValueError, match="không hợp lệ"):
        run_multi_camera_deepfake_control([-1], blank, tmp_path)
