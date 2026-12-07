"""Contract tests cho DeepfakeEffort (``deepfake_effort``) — ICML 2025 CLIP ViT-L/14 ONNX."""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

import imageguard.forensics.ml.deepfake_effort as dfe
from imageguard.core.config import load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import ImageDocument
from imageguard.forensics.fusion import AUX_METHODS, DEEPFAKE_METHODS
from imageguard.forensics.ml.deepfake_effort import (
    DeepfakeEffort,
    crop_face_square,
    preprocess,
    verdict_for_score,
)
from imageguard.forensics.registry import load_method
from tests.test_deepfake_cues import _doc as _base_doc


def _doc(arr: np.ndarray, *, layout: str = "single") -> ImageDocument:
    doc = _base_doc(arr)
    doc.capture_layout = layout
    return doc


def test_deepfake_effort_is_conclusive_ml_method() -> None:
    assert MethodName.DEEPFAKE_EFFORT not in AUX_METHODS
    assert MethodName.DEEPFAKE_EFFORT in DEEPFAKE_METHODS


def test_registry_loads_deepfake_effort() -> None:
    assert type(load_method("deepfake_effort")).__name__ == "DeepfakeEffort"


def test_preprocess_clip_norm_and_padding() -> None:
    img = np.full((120, 120, 3), 128, dtype=np.uint8)
    # Bbox chạm biên ảnh → padding reflect không được crash
    crop = crop_face_square(img, (0, 0, 100, 100), scale=1.3)
    assert crop is not None and crop.shape[0] == crop.shape[1]
    tensor = preprocess(img, (10, 10, 80, 80), scale=1.15)
    assert tensor is not None
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    assert np.isfinite(tensor).all()


def test_verdict_for_score_thresholds() -> None:
    assert verdict_for_score(0.85, 0.78, 0.55) is Verdict.SUSPICIOUS_INDICATION
    assert verdict_for_score(0.45, 0.78, 0.55) is Verdict.NO_INDICATION
    assert verdict_for_score(0.65, 0.78, 0.55) is Verdict.INCONCLUSIVE


def test_missing_model_returns_not_applicable(monkeypatch) -> None:
    monkeypatch.setattr(dfe, "model_integrity_error", lambda: "missing")
    res = DeepfakeEffort().analyze(_doc(np.zeros((64, 64, 3), np.uint8)), load_thresholds())
    assert res.method is MethodName.DEEPFAKE_EFFORT
    assert res.verdict is Verdict.NOT_APPLICABLE
    assert res.score is None


def test_corrupted_model_returns_error(monkeypatch) -> None:
    monkeypatch.setattr(dfe, "model_integrity_error", lambda: "sha256-mismatch")
    res = DeepfakeEffort().analyze(_doc(np.zeros((64, 64, 3), np.uint8)), load_thresholds())
    assert res.verdict is Verdict.ERROR


def test_dual_camera_layout_not_applicable() -> None:
    res = DeepfakeEffort().analyze(
        _doc(np.zeros((64, 64, 3), np.uint8), layout="dual_camera"), load_thresholds()
    )
    assert res.verdict is Verdict.NOT_APPLICABLE
    assert res.evidence["unavailable_reason"] == "unsupported_capture_layout"


def test_cancelled_returns_inconclusive() -> None:
    ev = threading.Event()
    ev.set()
    res = DeepfakeEffort().analyze(
        _doc(np.zeros((64, 64, 3), np.uint8)), load_thresholds(), cancel=ev
    )
    assert res.verdict is Verdict.INCONCLUSIVE


def test_analyze_suspicious_and_no_indication_with_stub(monkeypatch) -> None:
    cfg = load_thresholds()
    img = np.full((240, 240, 3), 140, dtype=np.uint8)
    monkeypatch.setattr(dfe, "model_integrity_error", lambda: None)
    monkeypatch.setattr(dfe, "yunet_integrity_error", lambda: None)
    monkeypatch.setattr(
        dfe,
        "detect_primary_face_details",
        lambda _bgr, _max: ((60, 50, 120, 130), 0.99, np.zeros((5, 2), np.float32)),
    )

    monkeypatch.setattr(dfe, "infer_fake_prob", lambda _t: 0.93)
    res_fake = DeepfakeEffort().analyze(_doc(img), cfg)
    assert res_fake.verdict is Verdict.SUSPICIOUS_INDICATION
    assert res_fake.score == pytest.approx(0.93)
    assert res_fake.mask is not None and bool(res_fake.mask.any())
    assert res_fake.heatmap is not None and res_fake.heatmap.dtype == np.float32
    assert float(res_fake.heatmap.max()) <= 1.0 and float(res_fake.heatmap.max()) > 0.5
    # Nền ngoài mask phải sạch (heatmap == 0) và góc hộp không bị tô vuông cứng
    assert float(res_fake.heatmap[res_fake.mask == 0].max()) == 0.0
    assert int(res_fake.mask[50, 60]) == 0  # góc trên-trái bbox là nền ngoài bầu dục mặt
    assert res_fake.evidence["model_available"] is True
    assert res_fake.evidence["localization"] in {"bisenet_face_contour", "face_oval"}

    monkeypatch.setattr(dfe, "infer_fake_prob", lambda _t: 0.62)
    res_gray = DeepfakeEffort().analyze(_doc(img), cfg)
    assert res_gray.verdict is Verdict.INCONCLUSIVE
    assert res_gray.mask is None
    assert res_gray.heatmap is None

    monkeypatch.setattr(dfe, "infer_fake_prob", lambda _t: 0.42)
    res_real = DeepfakeEffort().analyze(_doc(img), cfg)
    assert res_real.verdict is Verdict.NO_INDICATION
    assert res_real.mask is None
    assert res_real.heatmap is None


@pytest.mark.skipif(
    dfe.model_integrity_error() is not None
    or not Path("data/clips/real_camera_cam1_20261205T192705.mp4").is_file()
    or not Path("data/clip_swap_real_asian_male.mp4").is_file(),
    reason="Effort ONNX model or real/swap 4:2:0 clips not present",
)
def test_real_effort_onnx_separates_420_real_from_smooth_swap() -> None:
    """Kiểm chứng ONNX thật trên CPU .venv: clip thật <= 0,55 (NO_INDICATION) vs swap 4:2:0 >= 0,78 (SUSPICIOUS)."""
    cfg = load_thresholds()
    det = DeepfakeEffort()

    def _frame(path: str, idx: int = 20) -> np.ndarray:
        cap = cv2.VideoCapture(path)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        cap.release()
        assert ok and fr is not None
        return fr

    r_real = det.analyze(_doc(_frame("data/clips/real_camera_cam1_20261205T192705.mp4")), cfg)
    r_fake = det.analyze(_doc(_frame("data/clip_swap_real_asian_male.mp4")), cfg)
    assert r_real.verdict is Verdict.NO_INDICATION, (r_real.verdict, r_real.score)
    assert r_fake.verdict is Verdict.SUSPICIOUS_INDICATION, (r_fake.verdict, r_fake.score)
    assert r_fake.score is not None and r_real.score is not None
    assert r_fake.score - r_real.score >= 0.35
