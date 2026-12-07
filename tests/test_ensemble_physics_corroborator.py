"""Physics corroborator trong ``deepfake_ensemble`` (03/12).

Trước bản này, ensemble bỏ lỡ swap neural lossless: GenConViT nói FAKE 0,88
nhưng bị gate CoC (~0 trên ảnh số) chặn thành INCONCLUSIVE, trong khi
``deepfake_physics`` (không nằm trong ensemble) bắt cùng ảnh ở 0,97.
Test dùng fake member + stub physics nên không cần ONNX — chứng minh LUẬT,
không phụ thuộc trọng số model.
"""

from __future__ import annotations

import threading

import pytest

from imageguard.core.config import clone_with_overrides, load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.forensics.ml import deepfake_ensemble as mod
from imageguard.forensics.ml.deepfake_ensemble import DeepfakeEnsemble
from tests.test_deepfake_cues import _doc, _synthetic_face_frame
from tests.test_deepfake_ensemble import _FakeMember, _result


def _members(ml_score: float):
    """GenConViT SUSPICIOUS (nếu >=0.7) + cues thấp + CoC ~0 (ảnh số)."""
    ml_verdict = (
        Verdict.SUSPICIOUS_INDICATION if ml_score >= 0.7 else Verdict.INCONCLUSIVE
    )
    return {
        "DeepfakeCues": _FakeMember(_result(0.1, Verdict.NO_INDICATION)),
        "DeepfakeGenConViT": _FakeMember(
            _result(ml_score, ml_verdict, method=MethodName.DEEPFAKE_ML)
        ),
        "DeepfakeScreenCoC": _FakeMember(
            _result(0.0, Verdict.NO_INDICATION, method=MethodName.DEEPFAKE_SCREEN_COC)
        ),
        "DeepfakeEffort": _FakeMember(
            _result(None, Verdict.NOT_APPLICABLE, method=MethodName.DEEPFAKE_EFFORT)
        ),
    }


def _run(monkeypatch, ml_score: float, physics: dict | None, cfg=None):
    for cls, member in _members(ml_score).items():
        monkeypatch.setattr(mod, cls, lambda _m=member: _m)
    if physics is None:
        monkeypatch.setattr(
            DeepfakeEnsemble, "_physics_corroborator", lambda *_a, **_k: None
        )
    else:
        monkeypatch.setattr(
            DeepfakeEnsemble, "_physics_corroborator", lambda *_a, **_k: physics
        )
    return DeepfakeEnsemble().analyze(
        _doc(_synthetic_face_frame()), cfg or load_thresholds(), threading.Event()
    )


def _on_cfg():
    return clone_with_overrides(
        load_thresholds(),
        {"deepfake_ensemble": {"physics_corroborated_ml_thresh": 0.70}},
    )


def test_physics_suspicious_promotes_despite_coc_gate(monkeypatch) -> None:
    """GenConViT 0,88 < promotion 0,90, CoC ~0 → trước đây INCONCLUSIVE."""
    res = _run(
        monkeypatch,
        0.88,
        {
            "available": True,
            "verdict": Verdict.SUSPICIOUS_INDICATION.value,
            "score": 0.97,
        },
    )
    assert res.verdict is Verdict.SUSPICIOUS_INDICATION
    assert res.evidence["promoted_from_member"] == "deepfake_physics"
    assert res.evidence["physics_corroborator"]["score"] == 0.97
    assert res.score == pytest.approx(0.97)
    assert res.evidence["raw_combined_score"] == pytest.approx(
        (0.1 * 1.0 + 0.88 * 2.0 + 0.0 * 1.5) / 4.5, abs=1e-5
    )


def test_physics_suspicious_promotes_even_if_genconvit_misses(monkeypatch) -> None:
    """dev1 lossless: GenConViT 0,38 (trượt) nhưng physics 0,975 → vẫn bắt."""
    res = _run(
        monkeypatch,
        0.38,
        {
            "available": True,
            "verdict": Verdict.SUSPICIOUS_INDICATION.value,
            "score": 0.975,
        },
    )
    assert res.verdict is Verdict.SUSPICIOUS_INDICATION
    assert res.evidence["promoted_from_member"] == "deepfake_physics"
    assert res.score == pytest.approx(0.975)


def test_physics_clean_does_not_promote_on_its_own(monkeypatch) -> None:
    """Physics im + GenConViT thấp: không ai được promote (ảnh thật)."""
    res = _run(
        monkeypatch,
        0.20,
        {"available": True, "verdict": Verdict.NO_INDICATION.value, "score": 0.0},
    )
    assert res.verdict is not Verdict.SUSPICIOUS_INDICATION


def test_physics_corroborated_ml_thresh_off_by_default(monkeypatch) -> None:
    """Mặc định 1.01 = TẮT: giữ đúng hành vi C6 đã hiệu chuẩn (FPR <= 5%)."""
    cfg = load_thresholds()
    assert float(cfg.value("deepfake_ensemble", "physics_corroborated_ml_thresh")) > 1.0
    res = _run(
        monkeypatch,
        0.80,
        {"available": True, "verdict": Verdict.NO_INDICATION.value, "score": 0.02},
        cfg,
    )
    assert res.verdict is not Verdict.SUSPICIOUS_INDICATION
    assert res.evidence["promotion_blocked_reason"] == "below_promotion_ml_thresh"


def test_physics_corroborated_ml_thresh_on_catches_compressed_swap(monkeypatch) -> None:
    """Bật 0.70: physics im (JPEG san phẳng CFA) + GenConViT 0.82 → bắt."""
    res = _run(
        monkeypatch,
        0.82,
        {"available": True, "verdict": Verdict.NO_INDICATION.value, "score": 0.02},
        _on_cfg(),
    )
    assert res.verdict is Verdict.SUSPICIOUS_INDICATION
    assert res.evidence["promoted_from_member"] == "deepfake_ml+physics_clean"
    assert res.score == pytest.approx(0.82)


def test_physics_corroborated_ml_thresh_on_spares_real_below_threshold(
    monkeypatch,
) -> None:
    """Ảnh thật có GenConViT 0,52 (đo tối đa thực tế) → không bị bắt."""
    res = _run(
        monkeypatch,
        0.52,
        {"available": True, "verdict": Verdict.NO_INDICATION.value, "score": 0.0},
        _on_cfg(),
    )
    assert res.verdict is not Verdict.SUSPICIOUS_INDICATION


def test_physics_corroborated_aligned_crop_catches_when_tight_misses(
    monkeypatch,
) -> None:
    """Lượt xem thứ hai: tight 0,19 (miss) nhưng crop ALIGNED 0,71 → bắt (dev0 q60)."""
    res = _run(
        monkeypatch,
        0.19,
        {
            "available": True,
            "verdict": Verdict.NO_INDICATION.value,
            "score": 0.25,
            "aligned_fake_frac": 0.71,
        },
        _on_cfg(),
    )
    assert res.verdict is Verdict.SUSPICIOUS_INDICATION
    assert res.evidence["promoted_from_member"] == "deepfake_ml+physics_clean"
    assert res.score == pytest.approx(0.71)


def test_physics_corroborated_aligned_crop_alone_never_promotes_when_off(
    monkeypatch,
) -> None:
    """Nhánh TẮT (mặc định): aligned 0,71 cũng không promote — giữ đúng C6."""
    res = _run(
        monkeypatch,
        0.19,
        {
            "available": True,
            "verdict": Verdict.NO_INDICATION.value,
            "score": 0.25,
            "aligned_fake_frac": 0.71,
        },
    )
    assert res.verdict is not Verdict.SUSPICIOUS_INDICATION


def test_physics_corroborated_aligned_below_threshold_does_not_promote(
    monkeypatch,
) -> None:
    """q70: tight 0,44 / aligned 0,48 < 0,70 → không bắt (không nới ngưỡng)."""
    res = _run(
        monkeypatch,
        0.44,
        {
            "available": True,
            "verdict": Verdict.NO_INDICATION.value,
            "score": 0.004,
            "aligned_fake_frac": 0.48,
        },
        _on_cfg(),
    )
    assert res.verdict is not Verdict.SUSPICIOUS_INDICATION


def test_physics_corroborated_real_aligned_worst_case_spared(monkeypatch) -> None:
    """Ảnh thật worst aligned 0,40 (đo thực tế) → không bị bắt."""
    res = _run(
        monkeypatch,
        0.30,
        {
            "available": True,
            "verdict": Verdict.NO_INDICATION.value,
            "score": 0.1,
            "aligned_fake_frac": 0.40,
        },
        _on_cfg(),
    )
    assert res.verdict is not Verdict.SUSPICIOUS_INDICATION


def test_physics_unavailable_keeps_legacy_behaviour(monkeypatch) -> None:
    """Thiếu YuNet / physics lỗi → ensemble về đúng hành vi cũ, không ERROR."""
    res = _run(monkeypatch, 0.88, {"available": False, "reason": "yunet_unavailable"})
    assert res.verdict is Verdict.INCONCLUSIVE
    assert res.evidence["promotion_blocked_reason"] == "below_promotion_ml_thresh"


def test_physics_none_keeps_legacy_behaviour(monkeypatch) -> None:
    """Physics trả None (cancel/thiếu model) → hành vi cũ."""
    res = _run(monkeypatch, 0.88, None)
    assert res.verdict is Verdict.INCONCLUSIVE


def test_physics_never_lowers_a_verdict(monkeypatch) -> None:
    """Combined SUSPICIOUS sẵn thì giữ nguyên dù physics im."""
    for cls, member in {
        "DeepfakeCues": _FakeMember(_result(0.9, Verdict.SUSPICIOUS_INDICATION)),
        "DeepfakeGenConViT": _FakeMember(
            _result(0.95, Verdict.SUSPICIOUS_INDICATION, method=MethodName.DEEPFAKE_ML)
        ),
        "DeepfakeScreenCoC": _FakeMember(
            _result(
                0.9,
                Verdict.SUSPICIOUS_INDICATION,
                method=MethodName.DEEPFAKE_SCREEN_COC,
            )
        ),
        "DeepfakeEffort": _FakeMember(
            _result(None, Verdict.NOT_APPLICABLE, method=MethodName.DEEPFAKE_EFFORT)
        ),
    }.items():
        monkeypatch.setattr(mod, cls, lambda _m=member: _m)
    monkeypatch.setattr(
        DeepfakeEnsemble,
        "_physics_corroborator",
        lambda *_a, **_k: {"available": True, "verdict": "no_indication", "score": 0.0},
    )
    res = DeepfakeEnsemble().analyze(
        _doc(_synthetic_face_frame()), load_thresholds(), threading.Event()
    )
    assert res.verdict is Verdict.SUSPICIOUS_INDICATION


def test_ml_score_helper_reads_member() -> None:
    assert (
        mod._ml_score(
            {
                "deepfake_ml": {
                    "available": True,
                    "verdict": "suspicious_indication",
                    "score": 0.8,
                }
            }
        )
        == 0.8
    )
    assert (
        mod._ml_score(
            {
                "deepfake_ml": {
                    "available": True,
                    "verdict": "no_indication",
                    "score": 0.8,
                }
            }
        )
        is None
    )
    assert mod._ml_score({}) is None


def test_contract_three_members_unchanged(monkeypatch) -> None:
    """Physics KHÔNG vào trung bình có trọng số: score/members giữ đúng 3 member."""
    res = _run(
        monkeypatch,
        0.88,
        {
            "available": True,
            "verdict": Verdict.SUSPICIOUS_INDICATION.value,
            "score": 0.97,
        },
    )
    assert res.evidence["members_available"] == 3
    assert set(res.evidence["weights_used"]) == {
        "deepfake_cues",
        "deepfake_ml",
        "deepfake_screen",
    }
    # combined thô giữ trong raw_combined_score; score phản ánh promotion từ physics
    expected_raw = (0.1 * 1.0 + 0.88 * 2.0 + 0.0 * 1.5) / 4.5
    assert res.evidence["raw_combined_score"] == pytest.approx(expected_raw, abs=1e-5)
    assert res.score == pytest.approx(0.97)
