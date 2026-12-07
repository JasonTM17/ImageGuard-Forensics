"""Unit tests for M1 wiring: Effort / SBI / TruFor across service, presets, video, ensemble, physics."""

from __future__ import annotations

import threading
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard import cli
from imageguard.core.config import clone_with_overrides, load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult
from imageguard.forensics.ml import deepfake_ensemble as ens_mod
from imageguard.forensics.ml.deepfake_ensemble import DeepfakeEnsemble
from imageguard.forensics.ml.deepfake_physics import (
    DeepfakePhysics,
    _merge_face_overlays,
)
from imageguard.forensics.registry import METHOD_SPECS
from imageguard.forensics.video import scan as video_scan
from imageguard.services.analysis_service import (
    _ONNX_DEEPFAKE_SPECS,
    DEFAULT_METHODS,
    AnalysisRequest,
    AnalysisService,
    _corroborate_deepfake_ml,
    _member_cache_key,
)
from imageguard.ui.method_presets import (
    ALL_ANALYZE_METHODS,
    CAMERA_AI_METHODS,
    DEEPFAKE_SCREENING_METHODS,
    DEFAULT_ANALYZE_METHODS,
    DEMO_COPYMOVE_METHODS,
    DEMO_DEEPFAKE_METHODS,
    DEMO_SPLICING_METHODS,
)
from tests.test_deepfake_cues import _doc, _synthetic_face_frame
from tests.test_deepfake_ensemble import _FakeMember, _result

# ---------- 1. Single-image defaults intact ----------


def test_single_image_defaults_preserved() -> None:
    expected = ("keypoint", "block", "ela")
    assert list(expected) == DEFAULT_METHODS
    assert cli._METHODS_DEFAULT_STR == "keypoint,block,ela"
    assert DEFAULT_ANALYZE_METHODS == expected
    assert DEMO_COPYMOVE_METHODS == expected
    req = AnalysisRequest(path=Path("probe.png"))
    assert req.methods == ["keypoint", "block", "ela"]


# ---------- 2. AnalysisService cache & corroboration ----------


@pytest.mark.parametrize(
    "spec",
    [
        "deepfake_ml",
        "deepfake_screen",
        "deepfake_physics",
        "deepfake_effort",
        "deepfake_sbi",
        "splicing_trufor",
    ],
)
def test_onnx_deepfake_specs_cached_under_own_key(spec: str) -> None:
    assert spec in _ONNX_DEEPFAKE_SPECS
    assert _member_cache_key(spec) == spec


@pytest.mark.parametrize("ensemble_first", [False, True])
def test_service_deduplicates_deepfake_effort_with_ensemble(
    monkeypatch, tmp_path: Path, ensemble_first: bool
) -> None:
    from imageguard.forensics.ml.deepfake_effort import DeepfakeEffort
    from imageguard.forensics.ml.deepfake_genconvit import DeepfakeGenConViT
    from imageguard.forensics.ml.deepfake_screen_coc import DeepfakeScreenCoC

    calls: Counter[MethodName] = Counter()

    def make_stub(method: MethodName, score: float | None, verdict: Verdict):
        def analyze(self, doc, cfg, cancel=None):
            calls[method] += 1
            res = _result(score, verdict, method=method)
            res.duration_ms = 12
            return res

        return analyze

    monkeypatch.setattr(
        DeepfakeGenConViT,
        "analyze",
        make_stub(MethodName.DEEPFAKE_ML, 0.2, Verdict.NO_INDICATION),
    )
    monkeypatch.setattr(
        DeepfakeScreenCoC,
        "analyze",
        make_stub(MethodName.DEEPFAKE_SCREEN_COC, 0.2, Verdict.NO_INDICATION),
    )
    monkeypatch.setattr(
        DeepfakeEffort,
        "analyze",
        make_stub(MethodName.DEEPFAKE_EFFORT, 0.91, Verdict.SUSPICIOUS_INDICATION),
    )

    path = tmp_path / "img.png"
    assert cv2.imwrite(str(path), _synthetic_face_frame())
    methods = (
        ["deepfake_ensemble", "deepfake_effort"]
        if ensemble_first
        else ["deepfake_effort", "deepfake_ensemble"]
    )
    rep = AnalysisService().analyze(
        AnalysisRequest(path=path, methods=methods, include_exif=False)
    )
    assert calls[MethodName.DEEPFAKE_EFFORT] == 1
    assert rep.overall_verdict is Verdict.SUSPICIOUS_INDICATION
    second = rep.methods[1]
    if ensemble_first:
        assert second.evidence.get("reused_inference") is True
        assert second.duration_ms == 0


@pytest.mark.parametrize(
    "corroborator",
    [
        MethodName.DEEPFAKE_EFFORT,
        MethodName.DEEPFAKE_SBI,
        MethodName.SPLICING_TRUFOR,
    ],
)
def test_corroborate_deepfake_ml_respects_new_conclusive_methods(
    corroborator: MethodName,
) -> None:
    phys = AlgorithmResult(
        method=MethodName.DEEPFAKE_PHYSICS,
        verdict=Verdict.NO_INDICATION,
        score=0.05,
        score_definition="phys",
    )
    ml = AlgorithmResult(
        method=MethodName.DEEPFAKE_ML,
        verdict=Verdict.SUSPICIOUS_INDICATION,
        score=0.78,
        score_definition="ml",
    )
    other = AlgorithmResult(
        method=corroborator,
        verdict=Verdict.SUSPICIOUS_INDICATION,
        score=0.92,
        score_definition="other",
    )
    out = _corroborate_deepfake_ml([phys, ml, other])
    ml_after = next(r for r in out if r.method is MethodName.DEEPFAKE_ML)
    assert ml_after.verdict is Verdict.SUSPICIOUS_INDICATION
    assert "corroboration_demoted" not in ml_after.evidence


@pytest.mark.parametrize(
    "protected",
    [
        MethodName.DEEPFAKE_EFFORT,
        MethodName.DEEPFAKE_SBI,
        MethodName.SPLICING_TRUFOR,
    ],
)
def test_corroborate_deepfake_ml_never_demotes_other_methods(
    protected: MethodName,
) -> None:
    phys = AlgorithmResult(
        method=MethodName.DEEPFAKE_PHYSICS,
        verdict=Verdict.NO_INDICATION,
        score=0.02,
        score_definition="phys",
    )
    other = AlgorithmResult(
        method=protected,
        verdict=Verdict.SUSPICIOUS_INDICATION,
        score=0.81,
        score_definition="other",
    )
    out = _corroborate_deepfake_ml([phys, other])
    after = next(r for r in out if r.method is protected)
    assert after.verdict is Verdict.SUSPICIOUS_INDICATION
    assert "corroboration_demoted" not in after.evidence


# ---------- 3. Method presets ----------


def test_presets_wiring_and_subset_invariants() -> None:
    assert {"splicing_trufor", "deepfake_sbi", "deepfake_effort"} <= set(CAMERA_AI_METHODS)
    assert "deepfake_effort" in DEEPFAKE_SCREENING_METHODS
    assert {"deepfake_effort", "deepfake_sbi"} <= set(DEMO_DEEPFAKE_METHODS)
    assert "block" not in DEMO_DEEPFAKE_METHODS
    assert "splicing_trufor" in DEMO_SPLICING_METHODS
    assert set(DEEPFAKE_SCREENING_METHODS) <= set(CAMERA_AI_METHODS)
    assert set(DEEPFAKE_SCREENING_METHODS) <= set(DEMO_DEEPFAKE_METHODS)
    assert set(CAMERA_AI_METHODS) <= set(ALL_ANALYZE_METHODS)
    assert "noise" not in CAMERA_AI_METHODS
    for group in (
        DEFAULT_ANALYZE_METHODS,
        CAMERA_AI_METHODS,
        DEEPFAKE_SCREENING_METHODS,
        DEMO_DEEPFAKE_METHODS,
        DEMO_SPLICING_METHODS,
        DEMO_COPYMOVE_METHODS,
        ALL_ANALYZE_METHODS,
    ):
        assert len(group) == len(set(group))
        assert set(group) <= set(METHOD_SPECS)


# ---------- 4. Video scan & CLI sync ----------


def test_video_defaults_cli_sync_and_onnx_availability(monkeypatch) -> None:
    assert "deepfake_effort" in video_scan.DEFAULT_VIDEO_METHODS
    assert "deepfake_physics" in video_scan.DEFAULT_VIDEO_METHODS
    assert cli._VIDEO_METHODS_DEFAULT_STR == ",".join(video_scan.DEFAULT_VIDEO_METHODS)

    for spec in ("deepfake_effort", "deepfake_sbi", "splicing_trufor"):
        assert spec in video_scan._ONNX_AVAILABILITY
        mod_path = video_scan._ONNX_AVAILABILITY[spec]
        import importlib

        mod = importlib.import_module(mod_path)
        assert callable(getattr(mod, "model_integrity_error", None))
        monkeypatch.setattr(mod, "model_integrity_error", lambda: "missing")
        avail, reason = video_scan._spec_availability(spec)
        assert avail is False and reason == "missing"

        monkeypatch.setattr(mod, "model_integrity_error", lambda: None)
        avail_ok, reason_ok = video_scan._spec_availability(spec)
        assert avail_ok is True and reason_ok == ""

    assert video_scan._VIDEO_MEMBER_CACHE_KEY["deepfake_effort"] == "deepfake_effort"
    assert video_scan._VIDEO_MEMBER_CACHE_KEY["deepfake_sbi"] == "deepfake_sbi"


def test_video_member_cache_deduplicates_effort_with_ensemble() -> None:
    calls = {"effort": 0, "ensemble": 0}

    class _EffortStub:
        def analyze(self, _doc, _cfg, _cancel=None):
            calls["effort"] += 1
            return _result(0.89, Verdict.SUSPICIOUS_INDICATION, method=MethodName.DEEPFAKE_EFFORT)

    effort_stub = _EffortStub()

    class _EnsStub:
        def analyze(self, _doc, _cfg, _cancel=None, *, run_member=None):
            calls["ensemble"] += 1
            assert run_member is not None
            r = run_member("deepfake_effort", effort_stub)
            assert r.score == pytest.approx(0.89)
            return _result(0.89, Verdict.SUSPICIOUS_INDICATION, method=MethodName.DEEPFAKE_ENSEMBLE)

    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    doc = _doc(arr)
    outcomes, _w, verdict, *_ = video_scan._evaluate_frame_methods(
        doc,
        0,
        "0,0",
        [("deepfake_effort", effort_stub), ("deepfake_ensemble", _EnsStub())],
        load_thresholds(),
        None,
    )
    assert verdict is Verdict.SUSPICIOUS_INDICATION
    assert len(outcomes) == 2
    assert calls == {"effort": 1, "ensemble": 1}


def test_video_rules_ab_demote_sbi_but_never_effort() -> None:
    phys_clean = video_scan.MethodOutcome(
        spec="deepfake_physics",
        verdict=Verdict.NO_INDICATION,
        score=0.05,
        evidence_summary={"sensor_intact": True, "chroma_420_detected": False},
    )
    phys_no_intact = video_scan.MethodOutcome(
        spec="deepfake_physics",
        verdict=Verdict.NO_INDICATION,
        score=0.20,
        evidence_summary={"sensor_intact": False, "chroma_420_detected": False},
    )
    effort_sus = video_scan.MethodOutcome(
        spec="deepfake_effort", verdict=Verdict.SUSPICIOUS_INDICATION, score=0.84
    )
    # Rule A & Rule B must never demote or clear deepfake_effort
    for phys in (phys_clean, phys_no_intact):
        v, dem, clr = video_scan._apply_physics_corroboration(
            [phys, effort_sus], Verdict.SUSPICIOUS_INDICATION
        )
        assert v is Verdict.SUSPICIOUS_INDICATION
        assert dem == [] and clr is False

    # Rule A demotes deepfake_sbi when physics is NO_INDICATION without sensor_intact clearance
    sbi_sus = video_scan.MethodOutcome(
        spec="deepfake_sbi", verdict=Verdict.SUSPICIOUS_INDICATION, score=0.92
    )
    v_a, dem_a, clr_a = video_scan._apply_physics_corroboration(
        [phys_no_intact, sbi_sus], Verdict.SUSPICIOUS_INDICATION
    )
    assert v_a is Verdict.INCONCLUSIVE
    assert dem_a == [("deepfake_sbi", 0.92)]
    assert clr_a is False

    # Rule B clears deepfake_sbi < 0.90 when sensor_intact=True & phys <= 0.10
    sbi_low_sus = video_scan.MethodOutcome(
        spec="deepfake_sbi", verdict=Verdict.SUSPICIOUS_INDICATION, score=0.85
    )
    v_b, dem_b, clr_b = video_scan._apply_physics_corroboration(
        [phys_clean, sbi_low_sus], Verdict.SUSPICIOUS_INDICATION
    )
    assert v_b is Verdict.NO_INDICATION
    assert dem_b == [("deepfake_sbi", 0.85)]
    assert clr_b is True


def test_outcome_from_result_preserves_face_scores_when_present() -> None:
    per_face = [{"face_index": 0, "roi_rect": [1, 2, 30, 40], "fake_prob": 0.9, "verdict": "suspicious_indication"}]
    with_faces = AlgorithmResult(
        method=MethodName.DEEPFAKE_EFFORT,
        verdict=Verdict.SUSPICIOUS_INDICATION,
        score=0.9,
        score_definition="effort",
        evidence={"per_face_scores": per_face, "suspicious_face_count": 1, "ignored": "x"},
    )
    o1 = video_scan._outcome_from_result("deepfake_effort", with_faces)
    assert o1.evidence_summary == {"per_face_scores": per_face, "suspicious_face_count": 1}

    without_faces = AlgorithmResult(
        method=MethodName.DEEPFAKE_ML,
        verdict=Verdict.NO_INDICATION,
        score=0.1,
        score_definition="ml",
        evidence={"ignored": "x"},
    )
    o2 = video_scan._outcome_from_result("deepfake_ml", without_faces)
    assert "per_face_scores" not in o2.evidence_summary
    assert "suspicious_face_count" not in o2.evidence_summary


# ---------- 5. DeepfakeEnsemble + thresholds.yaml + _physics_corroborator ----------


def test_thresholds_and_load_config_weight_deepfake_effort() -> None:
    cfg = load_thresholds()
    th = cfg.get("deepfake_ensemble", "weight_deepfake_effort")
    assert th.value == pytest.approx(2.0)
    assert th.range == (0.0, 10.0)

    zero_cfg = clone_with_overrides(cfg, {"deepfake_ensemble": {"weight_deepfake_effort": 0.0}})
    assert DeepfakeEnsemble._load_config(zero_cfg)["weights"]["weight_deepfake_effort"] == 0.0

    stripped = load_thresholds()
    stripped.raw["deepfake_ensemble"].pop("weight_deepfake_effort", None)
    assert DeepfakeEnsemble._load_config(stripped)["weights"]["weight_deepfake_effort"] == 2.0


def _valid_dip_model() -> dict:
    import hashlib

    from imageguard.evaluation.deepfake_training import fit_model
    from imageguard.forensics.auxiliary.deepfake_model import (
        FEATURE_NAMES,
        config_digest,
    )

    records = []
    for group in range(3):
        for label, level in (("real", 0.1), ("fake", 0.9)):
            sid = f"dev_{group}_{label}"
            records.append(
                {
                    "id": sid,
                    "source_group": f"video_{group}",
                    "label": label,
                    "split": "dev",
                    "sha256": hashlib.sha256(sid.encode()).hexdigest(),
                    "features": dict.fromkeys(FEATURE_NAMES, level + group * 0.01),
                }
            )
    model, _ = fit_model(
        records,
        config_sha256=config_digest(load_thresholds().raw),
        manifest_sha256="a" * 64,
        folds=3,
    )
    return model


def test_ensemble_member_specs_and_build_members_include_effort() -> None:
    from imageguard.forensics.ml.deepfake_effort import DeepfakeEffort

    assert ("deepfake_effort", "weight_deepfake_effort", "effort") in ens_mod.MEMBER_SPECS
    default_members = DeepfakeEnsemble()._build_members()
    learned_members = DeepfakeEnsemble(_valid_dip_model())._build_members()
    assert [k for k, _w, _m in default_members] == [
        "deepfake_cues",
        "deepfake_ml",
        "deepfake_screen",
        "deepfake_effort",
    ]
    assert [k for k, _w, _m in learned_members] == [
        "learned_dip",
        "deepfake_ml",
        "deepfake_screen",
        "deepfake_effort",
    ]
    assert isinstance(default_members[-1][2], DeepfakeEffort)
    assert isinstance(learned_members[-1][2], DeepfakeEffort)


def test_ensemble_weight_effort_zero_disables_member(monkeypatch) -> None:
    for cls, member in (
        ("DeepfakeCues", _FakeMember(_result(0.2, Verdict.NO_INDICATION))),
        ("DeepfakeGenConViT", _FakeMember(_result(0.2, Verdict.NO_INDICATION, method=MethodName.DEEPFAKE_ML))),
        ("DeepfakeScreenCoC", _FakeMember(_result(0.2, Verdict.NO_INDICATION, method=MethodName.DEEPFAKE_SCREEN_COC))),
        ("DeepfakeEffort", _FakeMember(_result(0.99, Verdict.SUSPICIOUS_INDICATION, method=MethodName.DEEPFAKE_EFFORT))),
    ):
        monkeypatch.setattr(ens_mod, cls, lambda _m=member: _m)
    cfg = clone_with_overrides(load_thresholds(), {"deepfake_ensemble": {"weight_deepfake_effort": 0.0}})
    res = DeepfakeEnsemble().analyze(_doc(_synthetic_face_frame()), cfg)
    assert res.verdict is Verdict.NO_INDICATION
    assert res.evidence["members_available"] == 3
    assert res.evidence["members"]["deepfake_effort"]["reason"] == "disabled_by_weight"


def test_ensemble_promoted_score_coherence_all_branches(monkeypatch) -> None:
    def run_case(ml_r, screen_r, phys_dict, *, cfg=None):
        for cls, member in (
            ("DeepfakeCues", _FakeMember(_result(0.1, Verdict.NO_INDICATION))),
            ("DeepfakeGenConViT", _FakeMember(ml_r)),
            ("DeepfakeScreenCoC", _FakeMember(screen_r)),
            ("DeepfakeEffort", _FakeMember(_result(None, Verdict.NOT_APPLICABLE, method=MethodName.DEEPFAKE_EFFORT))),
        ):
            monkeypatch.setattr(ens_mod, cls, lambda _m=member: _m)
        monkeypatch.setattr(DeepfakeEnsemble, "_physics_corroborator", lambda *_a, **_k: phys_dict)
        return DeepfakeEnsemble().analyze(_doc(_synthetic_face_frame()), cfg or load_thresholds())

    # 1. deepfake_ml promotion updates score to max(combined, ml_score)
    r_ml = run_case(
        _result(0.95, Verdict.SUSPICIOUS_INDICATION, method=MethodName.DEEPFAKE_ML),
        _result(None, Verdict.NOT_APPLICABLE, method=MethodName.DEEPFAKE_SCREEN_COC),
        None,
    )
    assert r_ml.evidence["promoted_from_member"] == "deepfake_ml"
    assert r_ml.score == pytest.approx(0.95)
    assert r_ml.evidence["raw_combined_score"] == pytest.approx((0.1 * 1.0 + 0.95 * 2.0) / 3.0, abs=1e-5)

    # 2. deepfake_screen promotion keeps combined score untouched (< fake_thresh)
    r_scr = run_case(
        _result(0.2, Verdict.INCONCLUSIVE, method=MethodName.DEEPFAKE_ML),
        _result(0.98, Verdict.SUSPICIOUS_INDICATION, method=MethodName.DEEPFAKE_SCREEN_COC),
        None,
    )
    assert r_scr.evidence["promoted_from_member"] == "deepfake_screen"
    expected_scr_raw = (0.1 * 1.0 + 0.2 * 2.0 + 0.98 * 1.5) / 4.5
    assert r_scr.score == pytest.approx(expected_scr_raw, abs=1e-5)
    assert r_scr.evidence["raw_combined_score"] == pytest.approx(expected_scr_raw, abs=1e-5)
    assert r_scr.score < load_thresholds().value("deepfake_ensemble", "fake_thresh")

    # 3. deepfake_ml+physics_clean takes max(combined, ml_score, aligned_fake_frac)
    on_cfg = clone_with_overrides(load_thresholds(), {"deepfake_ensemble": {"physics_corroborated_ml_thresh": 0.70}})
    r_corr = run_case(
        _result(0.80, Verdict.SUSPICIOUS_INDICATION, method=MethodName.DEEPFAKE_ML),
        _result(0.0, Verdict.NO_INDICATION, method=MethodName.DEEPFAKE_SCREEN_COC),
        {"available": True, "verdict": Verdict.NO_INDICATION.value, "score": 0.05, "aligned_fake_frac": 0.87},
        cfg=on_cfg,
    )
    assert r_corr.evidence["promoted_from_member"] == "deepfake_ml+physics_clean"
    assert r_corr.score == pytest.approx(0.87)
    assert r_corr.evidence["raw_combined_score"] == pytest.approx((0.1 * 1.0 + 0.80 * 2.0) / 4.5, abs=1e-5)


def test_physics_corroborator_skips_fake_frac_aligned_when_disabled(monkeypatch) -> None:
    import imageguard.forensics.ml.deepfake_genconvit as gc_mod
    import imageguard.forensics.ml.deepfake_physics as phys_mod
    import imageguard.forensics.ml.face_detect as fd_mod

    monkeypatch.setattr(fd_mod, "yunet_integrity_error", lambda: None)
    monkeypatch.setattr(
        fd_mod,
        "detect_primary_face_details",
        lambda *_a, **_k: ((10, 10, 80, 80), 0.99, np.zeros((5, 2), dtype=np.float32)),
    )
    monkeypatch.setattr(
        phys_mod.DeepfakePhysics,
        "analyze",
        lambda *_a, **_k: _result(0.05, Verdict.NO_INDICATION, method=MethodName.DEEPFAKE_PHYSICS),
    )

    aligned_calls = 0

    def fake_aligned(_bgr, _lm):
        nonlocal aligned_calls
        aligned_calls += 1
        return 0.77

    monkeypatch.setattr(gc_mod, "fake_frac_aligned", fake_aligned)

    doc = _doc(_synthetic_face_frame())
    ens = DeepfakeEnsemble()
    off_cfg = load_thresholds()  # default physics_corroborated_ml_thresh == 1.01 > 1.0
    detail_off = ens._physics_corroborator(doc, off_cfg, threading.Event())
    assert detail_off is not None and detail_off["available"] is True
    assert "aligned_fake_frac" not in detail_off
    assert aligned_calls == 0

    on_cfg = clone_with_overrides(off_cfg, {"deepfake_ensemble": {"physics_corroborated_ml_thresh": 0.70}})
    detail_on = ens._physics_corroborator(doc, on_cfg, threading.Event())
    assert detail_on is not None and detail_on["aligned_fake_frac"] == pytest.approx(0.77)
    assert aligned_calls == 1


# ---------- 6. DeepfakePhysics multi-face overlay isolation ----------


def test_deepfake_physics_analyze_only_masks_suspicious_faces(monkeypatch) -> None:
    import imageguard.forensics.ml.deepfake_physics as phys_mod

    monkeypatch.setattr(phys_mod, "yunet_integrity_error", lambda: None)
    monkeypatch.setattr(
        phys_mod,
        "detect_faces_details",
        lambda *_a, **_k: [
            ((10, 10, 40, 40), 0.95, np.zeros((5, 2), dtype=np.float32)),
            ((80, 80, 40, 40), 0.94, np.zeros((5, 2), dtype=np.float32)),
        ],
    )

    def stub_native(_bgr, bbox, _pts5, _cfg):
        x, y, _w, _h = bbox
        is_susp = x < 50
        return {
            "score": 0.75 if is_susp else 0.70,  # inconclusive face > 0.9 * 0.75
            "verdict": Verdict.SUSPICIOUS_INDICATION if is_susp else Verdict.INCONCLUSIVE,
            "cfa_kv_in": 0.2,
            "cfa_kv_out": 0.5,
            "cfa_kv_gap": 0.3,
            "cd_in": 1.5,
            "cd_out": 1.0,
            "cd_srm_ratio": 1.5,
            "bag8_gap": 0.1,
            "xray_seam_gap": 0.1,
            "dwt_hh_deficit": 0.0,
            "dct8_zero_deficit": 0.0,
            "fft_slope_delta": 0.5,
            "chroma_grid_gap": 0.1,
            "chroma_420_detected": False,
            "chroma_420_ratio": 1.0,
            "cfa_untrusted": False,
            "bisenet_used": False,
            "sensor_intact": False,
            "s_cfa": 0.8,
            "s_cd": 0.8,
            "s_fft": 0.2,
            "s_grid": 0.1,
            "s_bag": 0.1,
            "s_xray": 0.1,
            "s_dwt": 0.0,
            "s_dct": 0.0,
            "roi_bounds": (x, y, x + 30, y + 30),
            "face_mask_local": np.ones((30, 30), dtype=bool),
            "heatmap_local": np.full((30, 30), 0.8 if is_susp else 0.7, dtype=np.float32),
            "face_bbox": bbox,
        }

    monkeypatch.setattr(phys_mod, "analyze_face_physics_native", stub_native)
    arr = np.full((150, 150, 3), 128, dtype=np.uint8)
    res = DeepfakePhysics().analyze(_doc(arr), load_thresholds())
    assert res.verdict is Verdict.SUSPICIOUS_INDICATION
    assert res.mask is not None and res.heatmap is not None
    assert np.all(res.mask[10:40, 10:40] == 255)
    assert np.all(res.mask[80:110, 80:110] == 0)
    assert float(res.heatmap[80:110, 80:110].max()) == 0.0

    # Pure helper check: INCONCLUSIVE overall never emits mask
    assert _merge_face_overlays((50, 50), [], Verdict.INCONCLUSIVE, 0.5) == (None, None)
