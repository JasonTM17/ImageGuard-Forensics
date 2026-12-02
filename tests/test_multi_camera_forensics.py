"""Tests cho Multi-Camera Cross-Sensor Forensics (``deepfake_multicam``)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.core.config import load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import ImageDocument
from imageguard.evaluation.face_swap_demo import default_demo_face_paths
from imageguard.evaluation.neural_swap import NeuralFaceSwapper, neural_swap_error
from imageguard.forensics.ml.face_detect import yunet_integrity_error
from imageguard.forensics.ml.multi_camera_forensics import (
    DeepfakeMultiCam,
    analyze_dual_camera_pair,
    render_multicam_verification_plate,
)
from imageguard.forensics.registry import load_method


def _doc(
    bgr: np.ndarray, *, layout: str = "single", split_x: int | None = None
) -> ImageDocument:
    h, w = bgr.shape[:2]
    return ImageDocument(
        array=bgr,
        width=w,
        height=h,
        channels=3,
        image_format="png",
        sha256="b" * 64,
        file_bytes=int(bgr.nbytes),
        file_name="dual.png",
        exif={},
        capture_layout=layout,
        capture_split_x=split_x,
    )


def test_multicam_single_layout_not_applicable() -> None:
    cfg = load_thresholds()
    m = load_method("deepfake_multicam")
    assert isinstance(m, DeepfakeMultiCam)
    img = np.zeros((120, 240, 3), dtype=np.uint8)
    res = m.analyze(_doc(img, layout="single"), cfg)
    assert res.method is MethodName.DEEPFAKE_MULTICAM
    assert res.verdict is Verdict.NOT_APPLICABLE
    assert res.evidence["unavailable_reason"] == "single_camera_image"


def test_analyze_dual_camera_pair_identity_match_vs_mismatch() -> None:
    cfg = load_thresholds()
    dummy = np.zeros((120, 160, 3), dtype=np.uint8)
    emb_a = np.zeros(512, dtype=np.float32)
    emb_a[0] = 1.0
    emb_a_same = np.zeros(512, dtype=np.float32)
    emb_a_same[0] = 0.85
    emb_a_same[1] = float(np.sqrt(1.0 - 0.85**2))
    emb_b = np.zeros(512, dtype=np.float32)
    emb_b[1] = 1.0  # cos = 0.0 (identity mismatch)

    def _screen_same(_bgr, label, _cfg, _c):
        return {
            "label": label,
            "face_detected": True,
            "bbox": [10, 10, 40, 40],
            "physics_verdict": Verdict.NO_INDICATION.value,
            "physics_score": 0.05,
            "ml_verdict": Verdict.NO_INDICATION.value,
            "ml_score": 0.12,
            "suspicious": False,
            "risk": 0.12,
            "embedding": emb_a if "0" in label else emb_a_same,
            "pose": {"ear": 0.28, "mar": 0.10, "yaw_asym": 0.02},
        }

    real_out = analyze_dual_camera_pair(
        dummy,
        dummy,
        cfg,
        left_label="Cam 0",
        right_label="Cam 1",
        _screen_fn=_screen_same,
    )
    assert real_out["verdict"] is Verdict.NO_INDICATION
    assert real_out["cos_id"] == pytest.approx(0.85, abs=1e-3)
    assert real_out["suspect_camera"] == "none"

    def _screen_spoof(_bgr, label, _cfg, _c):
        is_right = "1" in label
        return {
            "label": label,
            "face_detected": True,
            "bbox": [10, 10, 40, 40],
            "physics_verdict": Verdict.SUSPICIOUS_INDICATION.value
            if is_right
            else Verdict.NO_INDICATION.value,
            "physics_score": 0.82 if is_right else 0.04,
            "ml_verdict": Verdict.NO_INDICATION.value,
            "ml_score": 0.15,
            "suspicious": is_right,
            "risk": 0.82 if is_right else 0.15,
            "embedding": emb_b if is_right else emb_a,
            "pose": {"ear": 0.28, "mar": 0.10, "yaw_asym": 0.02},
        }

    fake_out = analyze_dual_camera_pair(
        dummy,
        dummy,
        cfg,
        left_label="Cam 0",
        right_label="Cam 1",
        _screen_fn=_screen_spoof,
    )
    assert fake_out["verdict"] is Verdict.SUSPICIOUS_INDICATION
    assert fake_out["cos_id"] == pytest.approx(0.0, abs=1e-3)
    assert fake_out["suspect_camera"] == "right"

    plate = render_multicam_verification_plate(dummy, dummy, fake_out)
    assert plate.ndim == 3 and plate.shape[2] == 3 and plate.shape[0] > 400


def test_multicam_real_vs_swapped_assets() -> None:
    if yunet_integrity_error() is not None or neural_swap_error() is not None:
        pytest.skip("Thiếu YuNet hoặc neural swap ONNX")
    captures = sorted(Path("data/captures").glob("camera_burst_dev0_f0*.png"))
    _target, donor_path = default_demo_face_paths(Path("data"))
    if len(captures) < 2 or donor_path is None:
        pytest.skip("Thiếu ảnh mẫu burst hoặc mặt nguồn")

    cfg = load_thresholds()
    f0 = cv2.imread(str(captures[0]))
    f1 = cv2.imread(str(captures[1]))
    donor = cv2.imread(str(donor_path))
    assert f0 is not None and f1 is not None and donor is not None

    real_out = analyze_dual_camera_pair(f0, f1, cfg)
    assert real_out["verdict"] is Verdict.NO_INDICATION
    assert real_out["cos_id"] is not None and real_out["cos_id"] > 0.70

    sw = NeuralFaceSwapper()
    f1_fake, _ = sw.swap(f1, sw.prepare_source(donor))
    dual_fake = np.hstack([f0, f1_fake])
    res_method = DeepfakeMultiCam().analyze(
        _doc(dual_fake, layout="dual_side_by_side", split_x=f0.shape[1]), cfg
    )
    assert res_method.verdict is Verdict.SUSPICIOUS_INDICATION
    assert res_method.evidence["cos_id"] < 0.30
    assert res_method.evidence["suspect_camera"] == "right"
    assert res_method.mask is not None and np.any(res_method.mask > 0)
