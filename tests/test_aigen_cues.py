"""Tests aigen_cues — cue dấu hiệu ảnh sinh bởi AI (contract AUX + hành vi).

Bộ đối chứng:
- ảnh chụp camera thật (webcam burst) phải NO_INDICATION (0 cue bật);
- ảnh mô phỏng lưới upsampling GAN (zero-stuff / checkerboard) phải bật cue
  phổ và tối đa INCONCLUSIVE — không bao giờ SUSPICIOUS.
"""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.core.config import load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult, ImageDocument
from imageguard.forensics.auxiliary.aigen_cues import AigenCues
from imageguard.forensics.fusion import AUX_METHODS, combine
from imageguard.forensics.registry import load_method

AUX_ALLOWED = {Verdict.INCONCLUSIVE, Verdict.NO_INDICATION, Verdict.NOT_APPLICABLE}


def _doc(img: np.ndarray, name: str = "test.png") -> ImageDocument:
    bgr = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = bgr.shape[:2]
    return ImageDocument(
        array=bgr, width=w, height=h, channels=3, image_format="png",
        sha256="0" * 64, file_bytes=int(bgr.nbytes), file_name=name,
    )


def _photo_like(rng: np.random.Generator) -> ImageDocument:
    """Ảnh 'camera thật': nội dung fractal 1/f, chi tiết thay đổi theo vùng,
    nhiễu sensor, rồi qua nén JPEG như mọi ảnh camera thực tế (JPEG làm phổ
    gãy ở dải cao — slope đặc trưng ảnh thật đã nén)."""
    h, w = 384, 512
    octaves = []
    for k in (4, 8, 16, 32, 64):
        small = rng.normal(0, 1, (h // k, w // k)).astype(np.float32)
        up = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        octaves.append(up / float(k) ** 0.8)
    img = np.sum(octaves, axis=0)
    img = 128 + 90 * (img / (np.abs(img).max() + 1e-9))
    mask = cv2.resize(
        rng.normal(0, 1, (h // 64, w // 64)).astype(np.float32),
        (w, h), interpolation=cv2.INTER_CUBIC,
    )
    mask = np.clip((mask - 0.2) / 0.6, 0, 1)
    lp = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.4)
    img = img * (0.55 + 0.45 * mask) + 55 * mask * lp
    img = np.clip(img + rng.normal(0, 2.2, (h, w)), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    jimg = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return _doc(jimg, "photo_like.jpg")


def _gan_like_zero_stuff(rng: np.random.Generator) -> ImageDocument:
    """Ảnh mô phỏng artifact upsampling GAN: zero-stuff ×8 rồi blur nhẹ."""
    small = cv2.GaussianBlur(rng.normal(128, 40, (48, 64)).astype(np.float32), (0, 0), 1.2)
    up = np.zeros((384, 512), np.float32)
    up[::8, ::8] = small
    up = cv2.GaussianBlur(up, (0, 0), 0.8)
    img = np.clip(up + rng.normal(0, 1.0, (384, 512)), 0, 255)
    return _doc(img.astype(np.uint8), "gan_zero_stuff.png")


def test_registry_loads_aigen_cues() -> None:
    method = load_method("aigen_cues")
    assert method.name == MethodName.AIGEN_CUES.value


def test_aigen_cues_is_aux_and_never_suspicious() -> None:
    assert MethodName.AIGEN_CUES in AUX_METHODS
    source = Path("src/imageguard/forensics/auxiliary/aigen_cues.py").read_text(
        encoding="utf-8"
    )
    assert "Verdict.SUSPICIOUS_INDICATION" not in source


def test_thresholds_section_complete() -> None:
    cfg = load_thresholds()
    keys = {
        "min_side", "spec_max_side", "peak_z", "peak_window", "min_peaks",
        "peak_min_freq", "hf_band", "slope_low", "slope_high", "resid_block",
        "resid_sigma_floor", "resid_cov", "support_flags",
    }
    for key in keys:
        assert cfg.value("aigen_cues", key) is not None, f"thiếu aigen_cues.{key}"


def test_photo_like_has_no_cue_flags() -> None:
    cfg = load_thresholds()
    res = AigenCues().analyze(_photo_like(np.random.default_rng(4)), cfg, None)
    assert res.verdict is Verdict.NO_INDICATION
    assert res.score is not None and res.score == pytest.approx(0.0)
    assert not any(res.evidence["flags"].values())


def test_gan_like_flags_spectral_cues() -> None:
    cfg = load_thresholds()
    res = AigenCues().analyze(_gan_like_zero_stuff(np.random.default_rng(5)), cfg, None)
    assert res.verdict is Verdict.INCONCLUSIVE
    flags = res.evidence["flags"]
    assert flags["spectral_grid_peaks"] is True
    assert res.evidence["spectral_peaks"] >= cfg.value("aigen_cues", "min_peaks")
    assert 0 < res.score <= 1


def test_score_definition_present_when_scored() -> None:
    cfg = load_thresholds()
    for gen in (4, 5):
        rng = np.random.default_rng(gen)
        docs = [_photo_like(rng), _gan_like_zero_stuff(rng)]
        for doc in docs:
            res = AigenCues().analyze(doc, cfg, None)
            assert res.score is None or res.score_definition
            assert res.params_hash


def test_too_small_image_not_applicable() -> None:
    cfg = load_thresholds()
    small = np.zeros((96, 128, 3), np.uint8)
    res = AigenCues().analyze(_doc(small, "small.png"), cfg, None)
    assert res.verdict is Verdict.NOT_APPLICABLE
    assert res.evidence["reason"] == "too_small"
    assert res.score is None


def test_flat_image_not_applicable() -> None:
    cfg = load_thresholds()
    flat = np.full((256, 256, 3), 120, np.uint8)
    res = AigenCues().analyze(_doc(flat, "flat.png"), cfg, None)
    assert res.verdict is Verdict.NOT_APPLICABLE
    assert res.evidence["reason"] == "flat_image"


def test_cancel_returns_inconclusive() -> None:
    cfg = load_thresholds()
    cancel = threading.Event()
    cancel.set()
    res = AigenCues().analyze(_photo_like(np.random.default_rng(6)), cfg, cancel)
    assert res.verdict is Verdict.INCONCLUSIVE
    assert any("cancelled" in lim for lim in res.limitations)


def test_fusion_with_only_aigen_cue_never_suspicious() -> None:
    cfg = load_thresholds()
    res = AigenCues().analyze(_gan_like_zero_stuff(np.random.default_rng(7)), cfg, None)
    overall, _signals, _warnings = combine([res])
    assert overall in {Verdict.INCONCLUSIVE, Verdict.NO_INDICATION}


def test_forged_suspicious_aigen_result_is_promotable() -> None:
    """Fusion vẫn tôn trọng contract: nếu có kết quả SUSPICIOUS (giả định
    method kết luận được), fusion phải promote — aigen chỉ không tự sinh ra."""
    forged = AlgorithmResult(
        method=MethodName.AIGEN_CUES, verdict=Verdict.SUSPICIOUS_INDICATION,
        score=0.9, score_definition="forged for test",
    )
    overall, _signals, _warnings = combine([forged])
    assert overall is Verdict.SUSPICIOUS_INDICATION


def test_evidence_keys_complete() -> None:
    cfg = load_thresholds()
    res = AigenCues().analyze(_photo_like(np.random.default_rng(8)), cfg, None)
    for key in (
        "spectral_peaks", "hf_spectrum_slope", "residual_sigma_mean",
        "residual_sigma_cov", "flags", "scale", "cue_thresholds",
    ):
        assert key in res.evidence, f"thiếu evidence.{key}"
    assert set(res.evidence["flags"]) == {
        "spectral_grid_peaks", "hf_spectrum_slope", "residual_uniform",
    }
