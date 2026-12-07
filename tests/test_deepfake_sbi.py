"""Contract tests cho DeepfakeSBI (``deepfake_sbi``) — detector SBI ONNX."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

import imageguard.forensics.ml.deepfake_sbi as dsb
from imageguard.core.config import load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.forensics.fusion import AUX_METHODS, DEEPFAKE_METHODS, deepfake_screening_detail
from imageguard.forensics.ml.deepfake_sbi import (
    DeepfakeSBI,
    face_box_sbi,
    infer_fake_prob,
    preprocess,
    verdict_for_score,
)
from imageguard.forensics.registry import load_method
from tests.test_deepfake_cues import _doc

MODEL_PRESENT = (
    dsb.MODEL_PATH.is_file()
    and dsb.MODEL_PATH.stat().st_size == dsb.MODEL_BYTES
    and dsb.model_integrity_error() is None
)
needs_model = pytest.mark.skipif(not MODEL_PRESENT, reason="SBI ONNX weights not installed")

_BOX = np.array([40.0, 20.0, 220.0, 240.0], dtype=np.float32)
_RECT = (48, 60, 160, 170)


class _StubSession:
    """Logit giả [0, 2] → softmax = [0.119, 0.881]."""

    def run(self, outputs, inputs):  # noqa: ANN001, ANN201
        assert outputs == ["logits"]
        tensor = inputs["image"]
        assert tensor.shape == (1, 3, 256, 256) and tensor.dtype == np.float32
        return (np.array([[0.0, 2.0]], dtype=np.float32),)


def _ready(monkeypatch) -> None:
    monkeypatch.setattr(dsb, "model_integrity_error", lambda: None)
    monkeypatch.setattr(dsb, "yunet_integrity_error", lambda: None)
    monkeypatch.setattr(dsb, "_session", lambda: _StubSession())


# --- hàm thuần -------------------------------------------------------------
def test_verdict_boundary_mapping() -> None:
    assert verdict_for_score(0.9, 0.9, 0.3) is Verdict.SUSPICIOUS_INDICATION
    assert verdict_for_score(0.3, 0.9, 0.3) is Verdict.NO_INDICATION
    assert verdict_for_score(0.5, 0.9, 0.3) is Verdict.INCONCLUSIVE


def test_preprocess_tensor_layout_and_range() -> None:
    bgr = np.full((260, 260, 3), 128, dtype=np.uint8)
    tensor = preprocess(bgr, _BOX)
    assert tensor is not None
    assert tensor.shape == (1, 3, 256, 256)
    assert tensor.dtype == np.float32
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0
    assert preprocess(bgr, np.array([5.0, 5.0, 5.0, 5.0], np.float32)) is None


def test_preprocess_matches_shared_sbi_crop() -> None:
    """Tiền xử lí của app phải đúng là phép cắt dùng lúc train/benchmark."""
    from imageguard.forensics.ml.sbi_crop import crop_sbi_input

    rng = np.random.default_rng(3)
    bgr = rng.integers(0, 256, size=(300, 280, 3), dtype=np.uint8)
    expected = crop_sbi_input(bgr, _BOX, 256)
    got = preprocess(bgr, _BOX)
    assert got is not None and expected is not None
    np.testing.assert_allclose(got[0], expected.transpose(2, 0, 1), rtol=0, atol=1e-7)


def test_infer_fake_prob_softmax_and_invalid_output(monkeypatch) -> None:
    monkeypatch.setattr(dsb, "_session", lambda: _StubSession())
    prob = infer_fake_prob(np.zeros((1, 3, 256, 256), dtype=np.float32))
    assert prob == pytest.approx(np.exp(2.0) / (1.0 + np.exp(2.0)), abs=1e-6)

    class BadSession:
        def run(self, _outputs, _inputs):  # noqa: ANN001, ANN202
            return (np.array([[np.nan, 0.0]], dtype=np.float32),)

    monkeypatch.setattr(dsb, "_session", lambda: BadSession())
    with pytest.raises(ValueError, match="invalid SBI logits"):
        infer_fake_prob(np.zeros((1, 3, 256, 256), dtype=np.float32))


def test_face_box_sbi_reports_why_it_cannot_build(monkeypatch) -> None:
    monkeypatch.setattr(dsb, "detect_primary_face_details", lambda *_a, **_k: None)
    assert face_box_sbi(np.zeros((64, 64, 3), dtype=np.uint8), 1280) == "no_face"
    det = ((10, 10, 40, 50), 0.9, np.zeros((5, 2)))
    monkeypatch.setattr(dsb, "detect_primary_face_details", lambda *_a, **_k: det)
    import imageguard.evaluation.neural_swap as ns

    monkeypatch.setattr(ns, "fan68_available", lambda: False)
    assert face_box_sbi(np.zeros((64, 64, 3), dtype=np.uint8), 1280) == "landmarks_unavailable"
    monkeypatch.setattr(ns, "fan68_available", lambda: True)
    monkeypatch.setattr(ns, "refine_landmarks_68", lambda *_a, **_k: (np.zeros((5, 2)), None))
    assert face_box_sbi(np.zeros((64, 64, 3), dtype=np.uint8), 1280) == "landmarks_failed"


# --- hợp đồng method -------------------------------------------------------
def test_deepfake_sbi_is_conclusive_ml_method() -> None:
    assert MethodName.DEEPFAKE_SBI not in AUX_METHODS
    assert MethodName.DEEPFAKE_SBI in DEEPFAKE_METHODS


def test_registry_loads_deepfake_sbi() -> None:
    assert type(load_method("deepfake_sbi")).__name__ == "DeepfakeSBI"


def test_missing_model_is_not_applicable(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(dsb, "MODEL_PATH", tmp_path / "missing.onnx")
    result = DeepfakeSBI().analyze(_doc(np.zeros((96, 96, 3), dtype=np.uint8)), load_thresholds())
    assert result.method is MethodName.DEEPFAKE_SBI
    assert result.verdict is Verdict.NOT_APPLICABLE
    assert result.score is None
    assert result.mask is None
    assert result.evidence["model_available"] is False


def test_size_mismatch_is_error(monkeypatch, tmp_path: Path) -> None:
    bogus = tmp_path / "bogus.onnx"
    bogus.write_bytes(b"not-a-model")
    monkeypatch.setattr(dsb, "MODEL_PATH", bogus)
    result = DeepfakeSBI().analyze(_doc(np.zeros((96, 96, 3), dtype=np.uint8)), load_thresholds())
    assert result.verdict is Verdict.ERROR
    assert "integrity" in result.limitations[0]


def test_dual_layout_not_applicable(monkeypatch) -> None:
    _ready(monkeypatch)
    result = DeepfakeSBI().analyze(
        _doc(np.zeros((200, 100, 3), dtype=np.uint8), dual=True), load_thresholds()
    )
    assert result.verdict is Verdict.NOT_APPLICABLE
    assert result.evidence["unavailable_reason"] == "unsupported_capture_layout"


def test_no_face_is_not_applicable(monkeypatch) -> None:
    _ready(monkeypatch)
    monkeypatch.setattr(dsb, "face_box_sbi", lambda *_a, **_k: None)
    result = DeepfakeSBI().analyze(_doc(np.zeros((96, 96, 3), dtype=np.uint8)), load_thresholds())
    assert result.verdict is Verdict.NOT_APPLICABLE
    assert result.evidence["face_detected"] is False
    assert result.score is None


def test_missing_landmarks_is_not_applicable_with_reason(monkeypatch) -> None:
    _ready(monkeypatch)
    monkeypatch.setattr(dsb, "face_box_sbi", lambda *_a, **_k: "landmarks_unavailable")
    result = DeepfakeSBI().analyze(_doc(np.zeros((96, 96, 3), dtype=np.uint8)), load_thresholds())
    assert result.verdict is Verdict.NOT_APPLICABLE
    assert result.evidence["face_detected"] is True
    assert result.evidence["unavailable_reason"] == "landmarks_unavailable"
    assert result.score is None
    assert "2DFAN-4" in result.limitations[0]


def test_analyze_scores_face_and_maps_verdict(monkeypatch) -> None:
    _ready(monkeypatch)
    monkeypatch.setattr(dsb, "face_box_sbi", lambda *_a, **_k: (_BOX, _RECT, 0.93))
    cfg = load_thresholds()
    doc = _doc(np.zeros((300, 280, 3), dtype=np.uint8))

    cfg.raw["deepfake_sbi"]["fake_thresh"]["value"] = 0.95
    cfg.raw["deepfake_sbi"]["real_thresh"]["value"] = 0.30
    grey = DeepfakeSBI().analyze(doc, cfg, threading.Event())
    assert grey.verdict is Verdict.INCONCLUSIVE
    assert grey.score == pytest.approx(0.8808, abs=1e-3)
    assert grey.evidence["face_detected"] is True
    assert grey.evidence["roi_rect"] == list(_RECT)
    assert grey.evidence["model_sha256_16"] == dsb.MODEL_SHA256[:16]
    assert grey.mask is not None and grey.mask.shape == (300, 280)
    assert int(grey.mask.sum()) == 255 * _RECT[2] * _RECT[3]

    cfg.raw["deepfake_sbi"]["fake_thresh"]["value"] = 0.50
    flagged = DeepfakeSBI().analyze(doc, cfg, threading.Event())
    assert flagged.verdict is Verdict.SUSPICIOUS_INDICATION
    assert flagged.score == pytest.approx(0.8808, abs=1e-3)
    assert "deepfake" in flagged.limitations[0]

    cfg.raw["deepfake_sbi"]["fake_thresh"]["value"] = 0.95
    cfg.raw["deepfake_sbi"]["real_thresh"]["value"] = 0.30

    class _LowSession:
        """Logit đảo [2, 0] → softmax = [0.881, 0.119]."""

        def run(self, _outputs, _inputs):  # noqa: ANN001, ANN202
            return (np.array([[2.0, 0.0]], dtype=np.float32),)

    monkeypatch.setattr(dsb, "_session", lambda: _LowSession())
    clear = DeepfakeSBI().analyze(doc, cfg, threading.Event())
    assert clear.verdict is Verdict.NO_INDICATION
    assert clear.score == pytest.approx(0.1192, abs=1e-3)
    assert clear.mask is None


def test_screening_detail_counts_sbi_as_ml_screening(monkeypatch) -> None:
    _ready(monkeypatch)
    monkeypatch.setattr(dsb, "face_box_sbi", lambda *_a, **_k: (_BOX, _RECT, 0.93))
    result = DeepfakeSBI().analyze(
        _doc(np.zeros((300, 280, 3), dtype=np.uint8)), load_thresholds(), threading.Event()
    )
    assert deepfake_screening_detail([result]) == "đã sàng lọc vùng mặt."


def test_cancelled_before_run_is_inconclusive(monkeypatch) -> None:
    _ready(monkeypatch)
    cancel = threading.Event()
    cancel.set()
    result = DeepfakeSBI().analyze(
        _doc(np.zeros((96, 96, 3), dtype=np.uint8)), load_thresholds(), cancel
    )
    assert result.verdict is Verdict.INCONCLUSIVE
    assert result.evidence["unavailable_reason"] == "cancelled"


@needs_model
def test_real_model_returns_finite_probability() -> None:
    prob = infer_fake_prob(np.zeros((1, 3, 256, 256), dtype=np.float32))
    assert 0.0 <= prob <= 1.0
