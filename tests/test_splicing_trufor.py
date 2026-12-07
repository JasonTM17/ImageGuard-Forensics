"""Contract & real-ONNX tests cho SplicingTruFor (``splicing_trufor``) — CVPR 2023."""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

import imageguard.forensics.ml.splicing_trufor as tru
from imageguard.core.config import load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import ImageDocument
from imageguard.evaluation.benchmark_calibration import pixel_f1_iou
from imageguard.forensics.fusion import AUX_METHODS, DEEPFAKE_METHODS
from imageguard.forensics.ml.splicing_trufor import (
    SplicingTruFor,
    preprocess_trufor,
    verdict_for_score,
)
from imageguard.forensics.registry import load_method
from tests.test_deepfake_cues import _doc as _base_doc


def _doc(arr: np.ndarray, *, layout: str = "single") -> ImageDocument:
    doc = _base_doc(arr)
    doc.capture_layout = layout
    return doc


def test_splicing_trufor_is_conclusive_non_deepfake_method() -> None:
    assert MethodName.SPLICING_TRUFOR not in AUX_METHODS
    assert MethodName.SPLICING_TRUFOR not in DEEPFAKE_METHODS
    assert type(load_method("splicing_trufor")).__name__ == "SplicingTruFor"


def test_preprocess_buckets_and_divisible_by_32() -> None:
    for shape in ((300, 300, 3), (480, 720, 3), (720, 480, 3), (1200, 900, 3)):
        img = np.full(shape, 128, dtype=np.uint8)
        tensor, (oh, ow, rh, rw) = preprocess_trufor(img, max_side=512)
        assert tensor.ndim == 4 and tensor.shape[:2] == (1, 3)
        assert tensor.shape[2] % 32 == 0 and tensor.shape[3] % 32 == 0
        assert (oh, ow) == shape[:2]
        assert 32 <= rh <= tensor.shape[2] and 32 <= rw <= tensor.shape[3]
        assert tensor.dtype == np.float32 and np.isfinite(tensor).all()


def test_verdict_thresholds_and_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    assert verdict_for_score(0.80, 0.65, 0.35) is Verdict.SUSPICIOUS_INDICATION
    assert verdict_for_score(0.50, 0.65, 0.35) is Verdict.INCONCLUSIVE
    assert verdict_for_score(0.20, 0.65, 0.35) is Verdict.NO_INDICATION

    cfg = load_thresholds()
    small = np.zeros((32, 32, 3), dtype=np.uint8)
    monkeypatch.setattr(tru, "model_integrity_error", lambda: None)
    assert SplicingTruFor().analyze(_doc(small), cfg).verdict is Verdict.NOT_APPLICABLE

    monkeypatch.setattr(tru, "model_integrity_error", lambda: "missing")
    assert SplicingTruFor().analyze(_doc(np.zeros((128, 128, 3), np.uint8)), cfg).verdict is Verdict.NOT_APPLICABLE

    monkeypatch.setattr(tru, "model_integrity_error", lambda: "sha256-mismatch")
    assert SplicingTruFor().analyze(_doc(np.zeros((128, 128, 3), np.uint8)), cfg).verdict is Verdict.ERROR

    assert (
        SplicingTruFor()
        .analyze(_doc(np.zeros((128, 128, 3), np.uint8), layout="dual_camera"), cfg)
        .verdict
        is Verdict.NOT_APPLICABLE
    )

    ev = threading.Event()
    ev.set()
    assert (
        SplicingTruFor().analyze(_doc(np.zeros((128, 128, 3), np.uint8)), cfg, cancel=ev).verdict
        is Verdict.INCONCLUSIVE
    )


def test_analyze_masks_only_suspicious_with_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_thresholds()
    img = np.full((256, 256, 3), 120, dtype=np.uint8)
    monkeypatch.setattr(tru, "model_integrity_error", lambda: None)

    def _stub(score: float):
        def _fn(tensor: np.ndarray):
            th, tw = tensor.shape[2], tensor.shape[3]
            pmap = np.zeros((th, tw), dtype=np.float32)
            pmap[60:140, 80:160] = 0.92
            cmap = np.full((th, tw), 0.85, dtype=np.float32)
            return pmap, cmap, score

        return _fn

    monkeypatch.setattr(tru, "infer_trufor", _stub(0.94))
    res_fake = SplicingTruFor().analyze(_doc(img), cfg)
    assert res_fake.verdict is Verdict.SUSPICIOUS_INDICATION
    assert res_fake.mask is not None and res_fake.mask.shape == (256, 256)
    assert int(res_fake.mask[100, 120]) == 255
    assert int(res_fake.mask[10, 10]) == 0
    assert res_fake.heatmap is not None and res_fake.heatmap.shape == (256, 256)
    assert res_fake.evidence["heatmap_scale"] == "probability_0_1"

    monkeypatch.setattr(tru, "infer_trufor", _stub(0.48))
    res_gray = SplicingTruFor().analyze(_doc(img), cfg)
    assert res_gray.verdict is Verdict.INCONCLUSIVE
    assert res_gray.mask is None
    assert res_gray.heatmap is not None and res_gray.heatmap.shape == (256, 256)
    assert res_gray.evidence["heatmap_scale"] == "probability_0_1"

    monkeypatch.setattr(tru, "infer_trufor", _stub(0.12))
    res_real = SplicingTruFor().analyze(_doc(img), cfg)
    assert res_real.verdict is Verdict.NO_INDICATION
    assert res_real.mask is None and res_real.heatmap is None
    assert res_real.evidence["heatmap_scale"] == "probability_0_1"


@pytest.mark.skipif(
    tru.model_integrity_error() is not None
    or not Path("data/comofod_base/001_O.png").is_file()
    or not Path("data/comofod_base/008_O.png").is_file(),
    reason="TruFor ONNX model or CoMoFoD authentic photos not present",
)
def test_real_trufor_onnx_localizes_cross_image_jpeg_splicing() -> None:
    """Kiểm chứng ONNX TruFor thật trên CPU .venv: ảnh gốc sạch vs splicing JPEG Q85 Pixel F1 >= 0,75."""
    cfg = load_thresholds()
    det = SplicingTruFor()
    bg = cv2.imread("data/comofod_base/001_O.png")
    src = cv2.imread("data/comofod_base/008_O.png")
    assert bg is not None and src is not None

    # 1. Ảnh gốc phải NO_INDICATION (không tô đỏ)
    r_real = det.analyze(_doc(bg), cfg)
    assert r_real.verdict is Verdict.NO_INDICATION, (r_real.verdict, r_real.score)
    assert r_real.mask is None

    # 2. Cắt ghép miếng từ ảnh khác (nén nguồn Q75) rồi lưu lại JPEG Q85
    ok, buf = cv2.imencode(".jpg", src, [cv2.IMWRITE_JPEG_QUALITY, 75])
    assert ok
    src_q = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    gt = np.zeros(bg.shape[:2], dtype=np.uint8)
    cv2.ellipse(gt, (260, 260), (75, 65), 0, 0, 360, 255, -1)
    spliced = bg.copy()
    spliced[gt > 0] = src_q[gt > 0]
    ok, buf2 = cv2.imencode(".jpg", spliced, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    spliced_q85 = cv2.imdecode(buf2, cv2.IMREAD_COLOR)

    r_fake = det.analyze(_doc(spliced_q85), cfg)
    assert r_fake.verdict is Verdict.SUSPICIOUS_INDICATION, (r_fake.verdict, r_fake.score)
    assert r_fake.mask is not None and r_fake.heatmap is not None
    metrics = pixel_f1_iou(r_fake.heatmap, gt, threshold=0.5)
    assert metrics["f1"] >= 0.75, metrics
