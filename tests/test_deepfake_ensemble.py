"""Contract & behavioral tests cho DeepfakeEnsemble (``deepfake_ensemble``).

Unit thuần cho hàm gộp điểm (không cần model thật) + behavioral test chạy
``analyze`` với các member giả monkeypatch — không cần weights ONNX/YuNet.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.core.config import load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult
from imageguard.evaluation import deepfake_ensemble_study as ens_study
from imageguard.forensics.fusion import AUX_METHODS, combine
from imageguard.forensics.ml import deepfake_ensemble as ens
from imageguard.forensics.ml.deepfake_ensemble import (
    DeepfakeEnsemble,
    combine_members,
    member_score,
)
from imageguard.forensics.registry import load_method
from imageguard.services.analysis_service import (
    _SPEC_TO_METHOD,
    AnalysisRequest,
    AnalysisService,
)
from tests.test_deepfake_cues import _doc, _synthetic_face_frame


def _result(
    score, verdict, *, method=MethodName.DEEPFAKE_CUES, mask=None
) -> AlgorithmResult:
    return AlgorithmResult(
        method=method,
        verdict=verdict,
        score=score,
        score_definition="fake-direction index [0,1] for tests",
        mask=mask,
        evidence={},
    )


class _FakeMember:
    def __init__(
        self, result: AlgorithmResult | None = None, exc: Exception | None = None
    ) -> None:
        self._result = result
        self._exc = exc

    def analyze(self, doc, cfg, cancel=None) -> AlgorithmResult:
        if self._exc is not None:
            raise self._exc
        return self._result


# ---------- member_score ----------


def test_member_score_contract() -> None:
    assert member_score(_result(0.42, Verdict.SUSPICIOUS_INDICATION)) == pytest.approx(
        0.42
    )
    assert member_score(_result(0.0, Verdict.NO_INDICATION)) == 0.0
    assert member_score(_result(1.0, Verdict.INCONCLUSIVE)) == 1.0
    assert member_score(_result(None, Verdict.INCONCLUSIVE)) is None
    assert member_score(_result(0.5, Verdict.ERROR)) is None
    assert member_score(_result(0.5, Verdict.NOT_APPLICABLE)) is None
    assert member_score(_result(1.5, Verdict.SUSPICIOUS_INDICATION)) is None
    assert member_score(_result(-0.1, Verdict.NO_INDICATION)) is None
    assert member_score(_result(float("nan"), Verdict.INCONCLUSIVE)) is None
    assert member_score(_result(True, Verdict.INCONCLUSIVE)) is None


# ---------- combine_members ----------


def test_combine_weighted_mean_and_verdicts() -> None:
    weights = {"a": 1.0, "b": 2.0, "c": 1.5}
    out = combine_members(
        {"a": 0.9, "b": 0.8, "c": 0.85},
        weights,
        min_members=2,
        fake_thresh=0.7,
        real_thresh=0.3,
    )
    assert out["combined"] == pytest.approx((0.9 * 1 + 0.8 * 2 + 0.85 * 1.5) / 4.5)
    assert out["verdict"] is Verdict.SUSPICIOUS_INDICATION
    assert out["agreement_fake_frac"] == pytest.approx(1.0)
    assert out["members_available"] == 3

    out_low = combine_members(
        {"a": 0.1, "b": 0.2, "c": 0.15},
        weights,
        min_members=2,
        fake_thresh=0.7,
        real_thresh=0.3,
    )
    assert out_low["verdict"] is Verdict.NO_INDICATION
    assert out_low["agreement_fake_frac"] == pytest.approx(0.0)

    out_mid = combine_members(
        {"a": 0.5, "b": 0.5, "c": 0.5},
        weights,
        min_members=2,
        fake_thresh=0.7,
        real_thresh=0.3,
    )
    assert out_mid["verdict"] is Verdict.INCONCLUSIVE


def test_combine_excludes_zero_weight_and_handles_empty() -> None:
    weights = {"a": 1.0, "b": 0.0}
    out = combine_members(
        {"a": 0.9, "b": 0.9}, weights, min_members=1, fake_thresh=0.7, real_thresh=0.3
    )
    assert out["combined"] == pytest.approx(0.9)
    assert out["weights_used"] == {"a": 1.0}

    empty = combine_members(
        {}, weights, min_members=1, fake_thresh=0.7, real_thresh=0.3
    )
    assert empty["combined"] is None
    assert empty["verdict"] is Verdict.NOT_APPLICABLE

    below_min = combine_members(
        {"a": 0.9}, {"a": 1.0}, min_members=2, fake_thresh=0.7, real_thresh=0.3
    )
    assert below_min["combined"] == pytest.approx(0.9)
    assert below_min["verdict"] is Verdict.INCONCLUSIVE


# ---------- wiring ----------


def test_registry_and_service_mapping() -> None:
    assert isinstance(load_method("deepfake_ensemble"), DeepfakeEnsemble)
    assert _SPEC_TO_METHOD["deepfake_ensemble"] is MethodName.DEEPFAKE_ENSEMBLE
    assert MethodName.DEEPFAKE_ENSEMBLE not in AUX_METHODS


def test_fusion_promotes_ensemble_suspicious() -> None:
    r = _result(0.9, Verdict.SUSPICIOUS_INDICATION, method=MethodName.DEEPFAKE_ENSEMBLE)
    verdict, signals, _ = combine([r])
    assert verdict is Verdict.SUSPICIOUS_INDICATION
    assert signals == ["deepfake_ensemble"]


def _patch_members(
    monkeypatch, cues=None, ml=None, screen=None, effort=None
) -> None:
    monkeypatch.setattr(ens, "DeepfakeCues", lambda: cues)
    monkeypatch.setattr(ens, "DeepfakeGenConViT", lambda: ml)
    monkeypatch.setattr(ens, "DeepfakeScreenCoC", lambda: screen)
    if effort is None:
        effort = _FakeMember(
            _result(None, Verdict.NOT_APPLICABLE, method=MethodName.DEEPFAKE_EFFORT)
        )
    monkeypatch.setattr(ens, "DeepfakeEffort", lambda: effort)


def test_analyze_combines_available_members(monkeypatch) -> None:
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:5, 2:5] = 255
    _patch_members(
        monkeypatch,
        cues=_FakeMember(_result(0.9, Verdict.INCONCLUSIVE)),
        ml=_FakeMember(
            _result(
                0.8,
                Verdict.SUSPICIOUS_INDICATION,
                method=MethodName.DEEPFAKE_ML,
                mask=mask,
            )
        ),
        screen=_FakeMember(
            _result(
                0.85,
                Verdict.SUSPICIOUS_INDICATION,
                method=MethodName.DEEPFAKE_SCREEN_COC,
            )
        ),
    )
    cfg = load_thresholds()
    res = DeepfakeEnsemble().analyze(_doc(_synthetic_face_frame()), cfg)
    assert res.method is MethodName.DEEPFAKE_ENSEMBLE
    assert res.verdict is Verdict.SUSPICIOUS_INDICATION
    assert res.score == pytest.approx(
        (0.9 * 1.0 + 0.8 * 2.0 + 0.85 * 1.5) / 4.5, abs=1e-3
    )
    ev = res.evidence
    assert ev["members_available"] == 3
    assert ev["agreement_fake_frac"] == pytest.approx(1.0)
    assert ev["members"]["deepfake_ml"]["available"] is True
    assert ev["members"]["deepfake_ml"]["score"] == pytest.approx(0.8)
    assert ev["mask_from"] == "deepfake_ml"
    assert res.mask is mask
    assert res.score_definition


def test_analyze_excludes_unavailable_members(monkeypatch) -> None:
    _patch_members(
        monkeypatch,
        cues=_FakeMember(_result(None, Verdict.NOT_APPLICABLE)),
        ml=_FakeMember(
            _result(0.9, Verdict.SUSPICIOUS_INDICATION, method=MethodName.DEEPFAKE_ML)
        ),
        screen=_FakeMember(
            _result(
                0.8,
                Verdict.SUSPICIOUS_INDICATION,
                method=MethodName.DEEPFAKE_SCREEN_COC,
            )
        ),
    )
    res = DeepfakeEnsemble().analyze(_doc(_synthetic_face_frame()), load_thresholds())
    assert res.verdict is Verdict.SUSPICIOUS_INDICATION
    assert res.evidence["members"]["deepfake_cues"]["available"] is False
    assert res.evidence["members"]["deepfake_cues"]["reason"] == "not_applicable"
    assert res.evidence["members_available"] == 2
    # chỉ 2 member: (0.9*2 + 0.8*1.5)/3.5
    assert res.score == pytest.approx((0.9 * 2.0 + 0.8 * 1.5) / 3.5, abs=1e-3)


def test_analyze_below_min_members_is_inconclusive(monkeypatch) -> None:
    _patch_members(
        monkeypatch,
        cues=_FakeMember(_result(None, Verdict.NOT_APPLICABLE)),
        ml=_FakeMember(
            _result(0.99, Verdict.SUSPICIOUS_INDICATION, method=MethodName.DEEPFAKE_ML)
        ),
        screen=_FakeMember(
            _result(None, Verdict.ERROR, method=MethodName.DEEPFAKE_SCREEN_COC)
        ),
    )
    res = DeepfakeEnsemble().analyze(_doc(_synthetic_face_frame()), load_thresholds())
    assert res.verdict is Verdict.INCONCLUSIVE
    assert res.evidence["members_available"] == 1
    assert any("detector khả dụng" in lim for lim in res.limitations)


@pytest.mark.parametrize("disable_all", [False, True])
def test_zero_weights_cannot_contribute_or_promote(monkeypatch, disable_all) -> None:
    cfg = load_thresholds()
    cfg.raw["deepfake_ensemble"]["weight_deepfake_cues"]["value"] = 0
    cfg.raw["deepfake_ensemble"]["weight_deepfake_screen"]["value"] = 0
    if disable_all:
        cfg.raw["deepfake_ensemble"]["weight_deepfake_ml"]["value"] = 0
    _patch_members(
        monkeypatch,
        cues=_FakeMember(_result(0.95, Verdict.INCONCLUSIVE)),
        ml=_FakeMember(
            _result(0.2, Verdict.NO_INDICATION, method=MethodName.DEEPFAKE_ML)
        ),
        screen=_FakeMember(
            _result(
                0.99,
                Verdict.SUSPICIOUS_INDICATION,
                method=MethodName.DEEPFAKE_SCREEN_COC,
            )
        ),
    )
    result = DeepfakeEnsemble().analyze(_doc(_synthetic_face_frame()), cfg)
    expected = Verdict.NOT_APPLICABLE if disable_all else Verdict.INCONCLUSIVE
    assert result.verdict is expected
    assert result.evidence["members_available"] == (0 if disable_all else 1)
    assert (
        result.evidence["members"]["deepfake_screen"]["reason"] == "disabled_by_weight"
    )
    assert result.evidence["promoted_from_member"] is None


@pytest.mark.parametrize("ensemble_first", [False, True])
def test_service_runs_each_onnx_member_once_per_request(
    monkeypatch, tmp_path, ensemble_first
) -> None:
    from collections import Counter

    from imageguard.forensics.ml.deepfake_genconvit import DeepfakeGenConViT
    from imageguard.forensics.ml.deepfake_screen_coc import DeepfakeScreenCoC

    calls = Counter()

    def detector(method, score, verdict):
        def analyze(self, doc, cfg, cancel=None):
            calls[method] += 1
            result = _result(score, verdict, method=method)
            result.duration_ms = 10
            return result

        return analyze

    monkeypatch.setattr(
        DeepfakeGenConViT,
        "analyze",
        detector(MethodName.DEEPFAKE_ML, 0.34, Verdict.INCONCLUSIVE),
    )
    monkeypatch.setattr(
        DeepfakeScreenCoC,
        "analyze",
        detector(MethodName.DEEPFAKE_SCREEN_COC, 0.99, Verdict.SUSPICIOUS_INDICATION),
    )
    ensemble = ["deepfake_ensemble"]
    standalone = ["deepfake_ml", "deepfake_screen"]
    methods = ensemble + standalone if ensemble_first else standalone + ensemble
    path = tmp_path / "image.png"
    assert cv2.imwrite(str(path), _synthetic_face_frame())
    service = AnalysisService()
    for count in (1, 2):
        report = service.analyze(
            AnalysisRequest(path=path, methods=methods, include_exif=False)
        )
        assert calls == {
            MethodName.DEEPFAKE_ML: count,
            MethodName.DEEPFAKE_SCREEN_COC: count,
        }
        assert [item.method for item in report.methods] == [
            _SPEC_TO_METHOD[key] for key in methods
        ]
        assert report.overall_verdict is Verdict.SUSPICIOUS_INDICATION
        assert report.methods[1 if ensemble_first else 0].duration_ms == (
            0 if ensemble_first else 10
        )


@pytest.mark.parametrize("has_screen_mask", [True, False])
def test_analyze_promotes_when_ml_member_suspicious_but_mean_is_gray(
    monkeypatch, has_screen_mask
) -> None:
    """Cues/GenConViT gray-zone scores must not hide a CoC/ML SUSPICIOUS member."""
    unrelated_mask = np.zeros((8, 8), dtype=np.uint8)
    screen_mask = np.ones((8, 8), dtype=np.uint8) if has_screen_mask else None
    _patch_members(
        monkeypatch,
        cues=_FakeMember(_result(0.39, Verdict.INCONCLUSIVE, mask=unrelated_mask)),
        ml=_FakeMember(
            _result(0.34, Verdict.INCONCLUSIVE, method=MethodName.DEEPFAKE_ML)
        ),
        screen=_FakeMember(
            _result(
                0.99,
                Verdict.SUSPICIOUS_INDICATION,
                method=MethodName.DEEPFAKE_SCREEN_COC,
                mask=screen_mask,
            )
        ),
    )
    res = DeepfakeEnsemble().analyze(_doc(_synthetic_face_frame()), load_thresholds())
    assert res.verdict is Verdict.SUSPICIOUS_INDICATION
    assert res.evidence["promoted_from_member"] == "deepfake_screen"
    assert res.evidence["mask_from"] == ("deepfake_screen" if has_screen_mask else None)
    assert res.mask is screen_mask
    assert res.score is not None and res.score < load_thresholds().value(
        "deepfake_ensemble", "fake_thresh"
    )
    overall, signals, _ = combine([res])
    assert overall is Verdict.SUSPICIOUS_INDICATION
    assert "deepfake_ensemble" in signals


def test_ensemble_keeps_score_below_threshold_for_benchmark(monkeypatch) -> None:
    below = 0.69997
    _patch_members(
        monkeypatch,
        cues=_FakeMember(_result(below, Verdict.INCONCLUSIVE)),
        ml=_FakeMember(
            _result(below, Verdict.INCONCLUSIVE, method=MethodName.DEEPFAKE_ML)
        ),
        screen=_FakeMember(
            _result(below, Verdict.INCONCLUSIVE, method=MethodName.DEEPFAKE_SCREEN_COC)
        ),
    )
    cfg = load_thresholds()
    result = DeepfakeEnsemble().analyze(_doc(_synthetic_face_frame()), cfg)
    assert result.verdict is Verdict.INCONCLUSIVE
    row = ens_study._result_entry("deepfake_ensemble", result)
    assert row["score"] == pytest.approx(below)
    assert result.evidence["members"]["deepfake_ml"]["score"] == below
    assert (
        ens_study.classification_metrics(
            [row["score"]],
            [False],
            threshold=cfg.value("deepfake_ensemble", "fake_thresh"),
        )["fp"]
        == 0
    )


def test_analyze_no_members_not_applicable(monkeypatch) -> None:
    _patch_members(
        monkeypatch,
        cues=_FakeMember(_result(None, Verdict.NOT_APPLICABLE)),
        ml=_FakeMember(exc=RuntimeError("boom")),
        screen=_FakeMember(_result(None, Verdict.NOT_APPLICABLE)),
    )
    res = DeepfakeEnsemble().analyze(_doc(_synthetic_face_frame()), load_thresholds())
    assert res.verdict is Verdict.NOT_APPLICABLE
    assert res.score is None
    assert res.evidence["members"]["deepfake_ml"]["reason"] == "error:RuntimeError"


def test_analyze_with_learned_model_uses_dip_weight(monkeypatch) -> None:
    monkeypatch.setattr(
        ens,
        "LearnedDeepfakeCues",
        lambda model: _FakeMember(_result(0.95, Verdict.INCONCLUSIVE)),
    )
    monkeypatch.setattr(
        ens,
        "DeepfakeGenConViT",
        lambda: _FakeMember(
            _result(0.2, Verdict.NO_INDICATION, method=MethodName.DEEPFAKE_ML)
        ),
    )
    monkeypatch.setattr(
        ens,
        "DeepfakeScreenCoC",
        lambda: _FakeMember(
            _result(0.2, Verdict.NO_INDICATION, method=MethodName.DEEPFAKE_SCREEN_COC)
        ),
    )
    monkeypatch.setattr(
        ens,
        "DeepfakeEffort",
        lambda: _FakeMember(
            _result(None, Verdict.NOT_APPLICABLE, method=MethodName.DEEPFAKE_EFFORT)
        ),
    )
    model = {"model_sha256": "a" * 64}
    res = DeepfakeEnsemble(model).analyze(
        _doc(_synthetic_face_frame()), load_thresholds()
    )
    ev = res.evidence
    assert ev["learned_model"] is True
    assert ev["model_sha256"] == "a" * 64
    assert "learned_dip" in ev["members"]
    assert "deepfake_cues" not in ev["members"]
    assert ev["members"]["learned_dip"]["weight"] == pytest.approx(
        load_thresholds().value("deepfake_ensemble", "weight_learned_dip")
    )
    # (0.95*2.0 + 0.2*2.0 + 0.2*1.5)/5.5 ≈ 0.4636 → vùng xám
    assert res.verdict is Verdict.INCONCLUSIVE
    assert res.score == pytest.approx(
        (0.95 * 2.0 + 0.2 * 2.0 + 0.2 * 1.5) / 5.5, abs=1e-3
    )


# ---------- evaluation study ----------


def test_classification_metrics_counts() -> None:
    m = ens_study.classification_metrics(
        [0.9, 0.8, 0.2, 0.1], [True, True, False, False], threshold=0.5
    )
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 0, 2, 0)
    assert m["accuracy"] == 1.0 and m["precision"] == 1.0 and m["recall"] == 1.0
    assert m["f1"] == 1.0 and m["specificity"] == 1.0
    m2 = ens_study.classification_metrics(
        [0.9, 0.4, 0.6, 0.1], [True, True, False, False], threshold=0.5
    )
    assert (m2["tp"], m2["fp"], m2["tn"], m2["fn"]) == (1, 1, 1, 1)
    assert m2["accuracy"] == 0.5
    assert (
        ens_study.classification_metrics([0.8, 0.2], [False, True], threshold=0.7)["f1"]
        == 0.0
    )
    with pytest.raises(ValueError):
        ens_study.classification_metrics([0.1], [True, False], threshold=0.5)


def _write_dataset(root: Path) -> dict:
    for name in ("real.png", "fake.png"):
        cv2.imwrite(
            str(root / name), _synthetic_face_frame(smooth_face=(name == "fake.png"))
        )
    manifest = {
        "version": 1,
        "samples": [
            {
                "id": "r1",
                "path": "real.png",
                "label": "real",
                "split": "test",
                "source_group": "g-real",
            },
            {
                "id": "f1",
                "path": "fake.png",
                "label": "fake",
                "split": "test",
                "source_group": "g-fake",
            },
        ],
    }
    return manifest


def test_ensemble_study_runs_detectors_and_ensemble(monkeypatch, tmp_path) -> None:
    from imageguard.evaluation import deepfake_ensemble_study as study

    class _ByName:
        def analyze(self, doc, cfg, cancel=None):
            fake = doc.file_name.startswith("fake")
            return AlgorithmResult(
                method=MethodName.DEEPFAKE_CUES,
                verdict=Verdict.SUSPICIOUS_INDICATION
                if fake
                else Verdict.NO_INDICATION,
                score=0.9 if fake else 0.1,
                score_definition="fake-direction index for tests",
                evidence={"cue_flag": fake},
            )

    monkeypatch.setattr(
        study,
        "_build_detectors",
        lambda model: {"cues": _ByName(), "ml": _ByName(), "screen": _ByName()},
    )

    class _FakeEnsemble:
        def __init__(self, model=None) -> None:
            pass

        def analyze(self, doc, cfg, cancel=None, *, run_member=None):
            fake = doc.file_name.startswith("fake")
            return AlgorithmResult(
                method=MethodName.DEEPFAKE_ENSEMBLE,
                verdict=Verdict.SUSPICIOUS_INDICATION
                if fake
                else Verdict.NO_INDICATION,
                score=0.85 if fake else 0.15,
                score_definition="weighted mean for tests",
                evidence={
                    "members_available": 3,
                    "agreement_fake_frac": 1.0 if fake else 0.0,
                },
            )

    monkeypatch.setattr(study, "DeepfakeEnsemble", _FakeEnsemble)
    manifest = _write_dataset(tmp_path)
    report = study.run_deepfake_ensemble_study(manifest, tmp_path, split="test")
    assert report["protocol"] == "deepfake-ensemble-study-v2"
    assert set(report["detectors"]) == {
        "deepfake_cues",
        "deepfake_ml",
        "deepfake_screen",
        "deepfake_ensemble",
    }
    for summary in report["detectors"].values():
        assert summary["coverage"] == 1.0
        assert summary["score_roc_auc_eligible"] == pytest.approx(1.0)
        m = summary["classification_at_threshold"]
        assert m["accuracy"] == 1.0 and m["f1"] == 1.0
    ens_rows = {
        row["id"]: row["detectors"]["deepfake_ensemble"] for row in report["samples"]
    }
    assert (
        report["detectors"]["deepfake_cues"]["runtime_decisions"]["decision_field"]
        == "cue_flag"
    )
    assert report["screening_stack"]["n_decided"] == 2
    assert report["screening_stack"]["classification_decided"]["accuracy"] == 1.0
    assert report["paired_scores"]["n_eligible_by_class"] == {"real": 1, "fake": 1}
    assert ens_rows["f1"]["score"] == pytest.approx(0.85)
    assert ens_rows["r1"]["score"] == pytest.approx(0.15)
    json.dumps(report, allow_nan=False)  # báo cáo phải JSON-able


def test_ensemble_study_parallel_workers_match_serial_and_overlap(
    monkeypatch, tmp_path
) -> None:
    from imageguard.evaluation import deepfake_ensemble_study as study

    manifest = _write_dataset(tmp_path)
    real_image = cv2.imread(str(tmp_path / "real.png"))
    fake_image = cv2.imread(str(tmp_path / "fake.png"))
    samples = []
    for index in range(4):
        real_name = f"real{index}.png"
        fake_name = f"fake{index}.png"
        real_variant = real_image.copy()
        fake_variant = fake_image.copy()
        real_variant[0, 0] = (index, 17, 31)
        fake_variant[0, 0] = (index, 23, 37)
        cv2.imwrite(str(tmp_path / real_name), real_variant)
        cv2.imwrite(str(tmp_path / fake_name), fake_variant)
        samples.extend(
            [
                {
                    "id": f"r{index}",
                    "path": real_name,
                    "label": "real",
                    "split": "test",
                    "source_group": f"g-real-{index}",
                },
                {
                    "id": f"f{index}",
                    "path": fake_name,
                    "label": "fake",
                    "split": "test",
                    "source_group": f"g-fake-{index}",
                },
            ]
        )
    manifest["samples"] = samples
    lock = threading.Lock()
    state = {"active": 0, "peak": 0}

    class _ByName:
        def analyze(self, doc, cfg, cancel=None):
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            try:
                time.sleep(0.02)
                fake = doc.file_name.startswith("fake")
                return AlgorithmResult(
                    method=MethodName.DEEPFAKE_CUES,
                    verdict=Verdict.SUSPICIOUS_INDICATION
                    if fake
                    else Verdict.NO_INDICATION,
                    score=0.9 if fake else 0.1,
                    score_definition="fake-direction index for tests",
                    evidence={"cue_flag": fake},
                )
            finally:
                with lock:
                    state["active"] -= 1

    monkeypatch.setattr(
        study,
        "_build_detectors",
        lambda model: {"cues": _ByName(), "ml": _ByName(), "screen": _ByName()},
    )

    class _FakeEnsemble:
        def __init__(self, model=None) -> None:
            pass

        def analyze(self, doc, cfg, cancel=None, *, run_member=None):
            fake = doc.file_name.startswith("fake")
            return AlgorithmResult(
                method=MethodName.DEEPFAKE_ENSEMBLE,
                verdict=Verdict.SUSPICIOUS_INDICATION
                if fake
                else Verdict.NO_INDICATION,
                score=0.85 if fake else 0.15,
                score_definition="weighted mean for tests",
                evidence={
                    "members_available": 3,
                    "agreement_fake_frac": 1.0 if fake else 0.0,
                },
            )

    monkeypatch.setattr(study, "DeepfakeEnsemble", _FakeEnsemble)

    serial = study.run_deepfake_ensemble_study(
        manifest, tmp_path, split="test", workers=1
    )
    with lock:
        state["active"] = 0
        state["peak"] = 0
    parallel = study.run_deepfake_ensemble_study(
        manifest, tmp_path, split="test", workers=4
    )

    assert parallel["samples"] == serial["samples"]
    assert parallel["detectors"] == serial["detectors"]
    assert state["peak"] >= 2
    with pytest.raises(ValueError, match="workers"):
        study.run_deepfake_ensemble_study(manifest, tmp_path, split="test", workers=0)


def test_ensemble_study_rejects_bad_split_and_empty_selection(tmp_path) -> None:
    manifest = _write_dataset(tmp_path)
    with pytest.raises(ValueError, match="split"):
        ens_study.run_deepfake_ensemble_study(manifest, tmp_path, split="train")  # type: ignore[arg-type]
    dev_only = {
        **manifest,
        "samples": [dict(s, split="dev") for s in manifest["samples"]],
    }
    with pytest.raises(ValueError, match="no test samples"):
        ens_study.run_deepfake_ensemble_study(dev_only, tmp_path, split="test")


def test_ensemble_study_rejects_model_on_dev(tmp_path) -> None:
    manifest = _write_dataset(tmp_path)
    dev_manifest = {
        **manifest,
        "samples": [dict(s, split="dev") for s in manifest["samples"]],
    }
    with pytest.raises(ValueError, match="only be evaluated on test"):
        ens_study.run_deepfake_ensemble_study(
            dev_manifest, tmp_path, split="dev", model={"fake": True}
        )


def test_study_counts_input_exclusions_and_uses_runtime_decisions(
    monkeypatch, tmp_path
) -> None:
    class Stub:
        def analyze(self, doc, cfg, *args, **kwargs):
            verdict = (
                Verdict.SUSPICIOUS_INDICATION
                if doc.file_name == "fake.png"
                else Verdict.INCONCLUSIVE
            )
            return _result(0.57, verdict, method=MethodName.DEEPFAKE_ENSEMBLE)

    manifest = _write_dataset(tmp_path)
    (tmp_path / "broken.png").write_bytes(b"not an image")
    manifest["samples"].append(
        {
            "id": "r2",
            "path": "broken.png",
            "label": "real",
            "split": "test",
            "source_group": "broken",
            "condition": "corrupt",
        }
    )
    monkeypatch.setattr(
        ens_study,
        "_build_detectors",
        lambda _: dict.fromkeys(("cues", "ml", "screen"), Stub()),
    )
    monkeypatch.setattr(ens_study, "DeepfakeEnsemble", lambda _: Stub())
    report = ens_study.run_deepfake_ensemble_study(manifest, tmp_path)
    summary = report["detectors"]["deepfake_ensemble"]
    assert summary["n_total"] == 3
    assert summary["coverage"] == pytest.approx(2 / 3)
    assert summary["classification_at_threshold"]["fn"] == 1
    decisions = summary["runtime_decisions"]
    assert decisions["n_decided"] == 1
    assert decisions["n_abstained"] == 1
    assert decisions["n_unavailable"] == 1
    assert decisions["classification_decided"]["tp"] == 1
    assert decisions["classification_decided"]["tn"] == 0
    assert decisions["by_class"]["real"]["flag_yield"] == 0.0
    assert decisions["by_class"]["fake"]["flag_yield"] == 1.0
    assert report["by_condition"]["corrupt"]["coverage"] == 0.0
    assert report["by_condition"]["corrupt"]["runtime_decisions"]["n_unavailable"] == 1


@pytest.mark.parametrize(
    ("verdict", "decision"),
    [
        (Verdict.SUSPICIOUS_INDICATION, "flagged"),
        (Verdict.NO_INDICATION, "not_flagged"),
    ],
)
def test_study_keeps_decisive_verdict_without_a_score(verdict, decision) -> None:
    result = _result(None, verdict, method=MethodName.DEEPFAKE_ML)
    entry = ens_study._result_entry("deepfake_ml", result)
    assert entry["runtime_decision"] == decision
    assert entry["score"] is None
    assert entry["exclusion_reason"] == "invalid_score"


def test_ensemble_prefers_ml_mask_over_cues_mask_without_promotion(monkeypatch) -> None:
    cues_mask = np.zeros((8, 8), dtype=np.uint8)
    ml_mask = np.ones((8, 8), dtype=np.uint8)
    screen_mask = np.full((8, 8), 2, dtype=np.uint8)
    _patch_members(
        monkeypatch,
        cues=_FakeMember(_result(0.85, Verdict.INCONCLUSIVE, mask=cues_mask)),
        ml=_FakeMember(
            _result(0.9, Verdict.SUSPICIOUS_INDICATION, method=MethodName.DEEPFAKE_ML, mask=ml_mask)
        ),
        screen=_FakeMember(
            _result(
                0.85,
                Verdict.SUSPICIOUS_INDICATION,
                method=MethodName.DEEPFAKE_SCREEN_COC,
                mask=screen_mask,
            )
        ),
    )
    res = DeepfakeEnsemble().analyze(_doc(_synthetic_face_frame()), load_thresholds())
    assert res.verdict is Verdict.SUSPICIOUS_INDICATION
    assert res.evidence["promoted_from_member"] is None
    assert res.evidence["mask_from"] == "deepfake_ml"
    assert res.mask is ml_mask


def test_ensemble_vetoes_genconvit_promotion_when_screen_is_clear(monkeypatch) -> None:
    _patch_members(
        monkeypatch,
        cues=_FakeMember(_result(0.20, Verdict.NO_INDICATION)),
        ml=_FakeMember(_result(0.95, Verdict.SUSPICIOUS_INDICATION, method=MethodName.DEEPFAKE_ML)),
        screen=_FakeMember(_result(0.10, Verdict.NO_INDICATION, method=MethodName.DEEPFAKE_SCREEN_COC)),
    )
    res = DeepfakeEnsemble().analyze(_doc(_synthetic_face_frame()), load_thresholds())
    assert res.verdict is Verdict.INCONCLUSIVE
    assert res.evidence["promoted_from_member"] is None
    assert res.evidence["promotion_blocked_by_screen_veto"] is True
    assert res.evidence["promotion_blocked_reason"] == "screen_clear_veto"
    assert "GenConViT-ED" in res.limitations[0]
    assert "deepfake_ml" in res.limitations[0]


def test_ensemble_allows_genconvit_promotion_when_screen_unavailable_and_above_gate(monkeypatch) -> None:
    _patch_members(
        monkeypatch,
        cues=_FakeMember(_result(0.15, Verdict.NO_INDICATION)),
        ml=_FakeMember(_result(0.95, Verdict.SUSPICIOUS_INDICATION, method=MethodName.DEEPFAKE_ML)),
        screen=_FakeMember(_result(None, Verdict.NOT_APPLICABLE, method=MethodName.DEEPFAKE_SCREEN_COC)),
    )
    res = DeepfakeEnsemble().analyze(_doc(_synthetic_face_frame()), load_thresholds())
    assert res.verdict is Verdict.SUSPICIOUS_INDICATION
    assert res.evidence["promoted_from_member"] == "deepfake_ml"
    assert res.evidence["promotion_blocked_by_screen_veto"] is False
    assert res.evidence["promotion_blocked_reason"] is None
    assert res.score == pytest.approx(0.95)
    assert res.evidence["raw_combined_score"] == pytest.approx(
        (0.15 * 1.0 + 0.95 * 2.0) / 3.0, abs=1e-5
    )


def test_ensemble_blocks_low_confidence_genconvit_promotion_even_without_screen(monkeypatch) -> None:
    _patch_members(
        monkeypatch,
        cues=_FakeMember(_result(0.20, Verdict.NO_INDICATION)),
        ml=_FakeMember(_result(0.75, Verdict.SUSPICIOUS_INDICATION, method=MethodName.DEEPFAKE_ML)),
        screen=_FakeMember(_result(None, Verdict.NOT_APPLICABLE, method=MethodName.DEEPFAKE_SCREEN_COC)),
    )
    res = DeepfakeEnsemble().analyze(_doc(_synthetic_face_frame()), load_thresholds())
    assert res.verdict is Verdict.INCONCLUSIVE
    assert res.evidence["promoted_from_member"] is None
    assert res.evidence["promotion_blocked_by_screen_veto"] is False
    assert res.evidence["promotion_blocked_reason"] == "below_promotion_ml_thresh"


def test_service_caches_deepfake_cues_across_standalone_and_ensemble(
    monkeypatch, tmp_path
) -> None:
    from collections import Counter

    from imageguard.forensics.auxiliary.deepfake_cues import DeepfakeCues
    from imageguard.forensics.ml.deepfake_genconvit import DeepfakeGenConViT
    from imageguard.forensics.ml.deepfake_screen_coc import DeepfakeScreenCoC

    calls = Counter()

    def count_call(method, score, verdict):
        def analyze(self, doc, cfg, cancel=None):
            calls[method] += 1
            return _result(score, verdict, method=method)

        return analyze

    monkeypatch.setattr(
        DeepfakeCues, "analyze", count_call(MethodName.DEEPFAKE_CUES, 0.2, Verdict.NO_INDICATION)
    )
    monkeypatch.setattr(
        DeepfakeGenConViT, "analyze", count_call(MethodName.DEEPFAKE_ML, 0.2, Verdict.NO_INDICATION)
    )
    monkeypatch.setattr(
        DeepfakeScreenCoC,
        "analyze",
        count_call(MethodName.DEEPFAKE_SCREEN_COC, 0.1, Verdict.NO_INDICATION),
    )
    from imageguard.forensics.ml.deepfake_effort import DeepfakeEffort

    monkeypatch.setattr(
        DeepfakeEffort,
        "analyze",
        count_call(MethodName.DEEPFAKE_EFFORT, None, Verdict.NOT_APPLICABLE),
    )
    path = tmp_path / "face.png"
    assert cv2.imwrite(str(path), _synthetic_face_frame())
    rep = AnalysisService().analyze(
        AnalysisRequest(path=path, methods=["deepfake", "deepfake_ensemble"], include_exif=False)
    )
    assert calls[MethodName.DEEPFAKE_CUES] == 1
    assert rep.overall_verdict is Verdict.NO_INDICATION


def test_analyze_combines_four_members_including_effort(monkeypatch) -> None:
    effort_mask = np.full((8, 8), 255, dtype=np.uint8)
    _patch_members(
        monkeypatch,
        cues=_FakeMember(_result(0.9, Verdict.INCONCLUSIVE)),
        ml=_FakeMember(
            _result(0.8, Verdict.SUSPICIOUS_INDICATION, method=MethodName.DEEPFAKE_ML)
        ),
        screen=_FakeMember(
            _result(0.85, Verdict.SUSPICIOUS_INDICATION, method=MethodName.DEEPFAKE_SCREEN_COC)
        ),
        effort=_FakeMember(
            _result(
                0.92,
                Verdict.SUSPICIOUS_INDICATION,
                method=MethodName.DEEPFAKE_EFFORT,
                mask=effort_mask,
            )
        ),
    )
    cfg = load_thresholds()
    res = DeepfakeEnsemble().analyze(_doc(_synthetic_face_frame()), cfg)
    assert res.verdict is Verdict.SUSPICIOUS_INDICATION
    expected = (0.9 * 1.0 + 0.8 * 2.0 + 0.85 * 1.5 + 0.92 * 2.0) / 6.5
    assert res.score == pytest.approx(expected, abs=1e-4)
    ev = res.evidence
    assert ev["members_available"] == 4
    assert ev["members"]["deepfake_effort"]["available"] is True
    assert ev["members"]["deepfake_effort"]["weight"] == pytest.approx(2.0)
    assert ev["mask_from"] == "deepfake_effort"
    assert res.mask is effort_mask


def test_analyze_with_learned_model_includes_effort_member(monkeypatch) -> None:
    monkeypatch.setattr(
        ens,
        "LearnedDeepfakeCues",
        lambda model: _FakeMember(_result(0.9, Verdict.INCONCLUSIVE)),
    )
    monkeypatch.setattr(
        ens,
        "DeepfakeGenConViT",
        lambda: _FakeMember(
            _result(0.2, Verdict.NO_INDICATION, method=MethodName.DEEPFAKE_ML)
        ),
    )
    monkeypatch.setattr(
        ens,
        "DeepfakeScreenCoC",
        lambda: _FakeMember(
            _result(0.2, Verdict.NO_INDICATION, method=MethodName.DEEPFAKE_SCREEN_COC)
        ),
    )
    monkeypatch.setattr(
        ens,
        "DeepfakeEffort",
        lambda: _FakeMember(
            _result(0.9, Verdict.SUSPICIOUS_INDICATION, method=MethodName.DEEPFAKE_EFFORT)
        ),
    )
    res = DeepfakeEnsemble({"model_sha256": "b" * 64}).analyze(
        _doc(_synthetic_face_frame()), load_thresholds()
    )
    assert res.evidence["members_available"] == 4
    assert "learned_dip" in res.evidence["members"]
    assert "deepfake_effort" in res.evidence["members"]
    expected = (0.9 * 2.0 + 0.2 * 2.0 + 0.2 * 1.5 + 0.9 * 2.0) / 7.5
    assert res.score == pytest.approx(expected, abs=1e-4)
