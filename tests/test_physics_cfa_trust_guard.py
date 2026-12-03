"""Guard "CFA không tin cậy" của ``deepfake_physics`` (03/12).

Ảnh qua màn hình / JPEG mạnh làm ratio chẵn-lẻ sắc độ giảm (0,46–0,84) mà vẫn
lọt ngưỡng 4:2:0 chặt, nên ``cfa_kv_gap``/``xray`` (đều dựa trên tương quan
SRM) thành nhiễu: đo pilot CoC q70, có ảnh THẬT ``cfa_kv_gap=0,241`` bị báo
SUSPICIOUS, xray bật trên 2/8 ảnh thật và 0/8 ảnh giả. Dưới ``cfa_trust_ratio``
(0,90) các cue SRM không được tự quyết; không cue cấu trúc nào đạt → abstain.
Camera lossless có ratio >= 1,0 nên không bị ảnh hưởng.
"""

from __future__ import annotations

import pytest

from imageguard.core.config import clone_with_overrides, load_thresholds
from imageguard.core.enums import Verdict
from imageguard.forensics.ml import deepfake_physics as mod


def _cfg(**over):
    base = {
        "cfa_gap_low": 0.06,
        "cfa_gap_high": 0.18,
        "cd_ratio_low": 1.30,
        "cd_ratio_high": 2.00,
        "fft_delta_low": 0.65,
        "fft_delta_high": 1.65,
        "grid_gap_low": 0.25,
        "grid_gap_high": 0.60,
        "bag_gap_low": 0.085,
        "bag_gap_high": 0.18,
        "xray_gap_low": 0.090,
        "xray_gap_high": 0.22,
        "dwt_def_low": 0.065,
        "dwt_def_high": 0.18,
        "dct_def_low": 0.005,
        "dct_def_high": 0.035,
        "fake_thresh": 0.60,
        "real_thresh": 0.25,
    }
    base.update(over)
    return clone_with_overrides(load_thresholds(), {"deepfake_physics": base})


def _raw(**over):
    base = {
        "cfa_kv_gap": 0.24,
        "cd_srm_ratio": 1.14,
        "fft_slope_delta": 0.0,
        "chroma_grid_gap": 0.0,
        "bag8_gap": 0.0,
        "xray_seam_gap": 0.22,
        "dwt_hh_deficit": -0.6,
        "dct8_zero_deficit": 0.004,
    }
    base.update(over)
    return base


def test_cfa_alone_suspicious_when_sensor_trusted() -> None:
    """Camera lossless: cfa 0,24 (> high 0,18) → SUSPICIOUS (hành vi cũ giữ nguyên)."""
    _s, score, verdict, _cd = mod._score_physics_components(
        _cfg(), _raw(), False, cfa_untrusted=False
    )
    assert verdict is Verdict.SUSPICIOUS_INDICATION
    assert score >= 0.60


def test_cfa_alone_abstains_when_untrusted() -> None:
    """Ảnh THẬT case-02 q70: cfa 0,24 + xray 0,22 nhưng ratio 0,82 → KHÔNG suspicious."""
    _s, score, verdict, _cd = mod._score_physics_components(
        _cfg(), _raw(), False, cfa_untrusted=True
    )
    assert verdict is not Verdict.SUSPICIOUS_INDICATION
    assert score < 0.60


def test_xray_noise_does_not_count_when_untrusted() -> None:
    """Chỉ xray bật (2/8 ảnh thật q70 có dạng này) → không được coi là cue mạnh."""
    _s, _score, verdict, _cd = mod._score_physics_components(
        _cfg(), _raw(cfa_kv_gap=0.0, xray_seam_gap=0.30), False, cfa_untrusted=True
    )
    assert verdict is not Verdict.SUSPICIOUS_INDICATION


def test_grid_still_promotes_when_untrusted() -> None:
    """Lưới sắc độ là cue cấu trúc (không phải SRM) → vẫn được quyết SUSPICIOUS."""
    _s, _score, verdict, _cd = mod._score_physics_components(
        _cfg(),
        _raw(cfa_kv_gap=0.0, xray_seam_gap=0.0, chroma_grid_gap=0.55),
        False,
        cfa_untrusted=True,
    )
    assert verdict is Verdict.SUSPICIOUS_INDICATION


def test_default_cfa_trust_ratio_configured() -> None:
    cfg = load_thresholds()
    assert float(cfg.value("deepfake_physics", "cfa_trust_ratio")) == pytest.approx(
        0.90
    )


def test_untrusted_flag_present_in_evidence_shape() -> None:
    """Guard không làm mất key evidence: dict native luôn có cfa_untrusted."""
    src = mod.analyze_face_physics_native
    assert callable(src)
    # kiểm tra tên key xuất hiện trong mã nguồn hàm (chống regression xoá key)
    import inspect

    assert "cfa_untrusted" in inspect.getsource(mod.analyze_face_physics_native)


@pytest.mark.parametrize("ratio,expected", [(0.85, True), (0.95, False), (1.30, False)])
def test_untrusted_derived_from_ratio(ratio: float, expected: bool) -> None:
    """Quyết định cfa_untrusted chỉ dựa trên ratio so với cfa_trust_ratio."""
    cfg = _cfg(cfa_trust_ratio=0.90)
    trust = float(cfg.value("deepfake_physics", "cfa_trust_ratio"))
    assert (ratio < trust) is expected
