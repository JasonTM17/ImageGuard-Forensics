"""Regression coverage for source-weighted and combined Deepfake screening."""

from __future__ import annotations

import pytest

from imageguard.evaluation import deepfake_ensemble_study as study

# Nghiên cứu replay lại giao thức ba lane đã đăng ký trước khi
# `deepfake_physics` tồn tại; vì vậy fixture ánh xạ theo lane của study,
# không theo preset UI (preset có thể mở rộng).
STUDY_LANES = tuple(study.SCREENING_METHODS)


def _row(label, group, *verdicts):
    decisions = {
        "suspicious_indication": "flagged",
        "no_indication": "not_flagged",
        "inconclusive": "abstained",
        "not_applicable": "unavailable",
        "error": "unavailable",
        None: "unavailable",
    }
    scores = {"flagged": 0.9, "not_flagged": 0.1, "abstained": 0.5, "unavailable": None}
    detectors = {}
    for key, verdict in zip(STUDY_LANES, verdicts, strict=True):
        decision = decisions[verdict]
        detectors[key] = {
            "verdict": verdict,
            "runtime_decision": decision,
            "score": scores[decision],
            "exclusion_reason": "fixture_unavailable"
            if decision == "unavailable"
            else None,
        }
    return {"label": label, "source_group": group, "detectors": detectors}


def test_macro_flag_rate_does_not_overweight_resampled_videos():
    flagged, clear, error = "suspicious_indication", "no_indication", "error"
    rows = [
        *[_row("real", "many", flagged, clear, flagged) for _ in range(9)],
        _row("real", "one", error, error, error),
    ]
    real = study._summarize_detector(rows, "deepfake_ml", 0.7)["runtime_decisions"][
        "by_class"
    ]["real"]

    assert real["flag_yield"] == pytest.approx(0.9)
    assert real["macro_source_flag_yield"] == pytest.approx(0.5)
    assert real["n_source_groups"] == 2
    assert real["unavailable"] == 1


def test_stack_retains_standalone_flags_and_does_not_treat_missing_results_as_clear():
    flagged, clear, gray = "suspicious_indication", "no_indication", "inconclusive"
    rows = [
        _row("real", "a", flagged, clear, gray),
        _row("real", "b", clear, "error", "not_applicable"),
        _row("real", "c", clear, gray, gray),
        _row("fake", "d", "error", clear, flagged),
        _row("fake", "d", "error", None, "not_applicable"),
    ]

    result = study.summarize_screening_stack(rows)

    assert tuple(result["methods"]) == STUDY_LANES
    assert result["decision_field"] == "fused_verdict"
    assert result["n_decided"] == 3
    assert result["n_abstained"] == result["n_unavailable"] == 1
    assert result["decision_coverage"] == pytest.approx(0.6)
    assert result["classification_decided"]["fp"] == 1
    assert result["classification_decided"]["tp"] == 1
    assert result["classification_decided"]["tn"] == 1
    assert result["by_class"]["fake"]["macro_source_flag_yield"] == pytest.approx(0.5)
    assert result["usable_method_counts"] == {"0": 1, "1": 1, "2": 1, "3": 2}
    assert result["clear_by_usable_method_count"] == {"1": 1, "2": 0, "3": 0}
    assert result["flagged_by_usable_method_count"] == {"1": 0, "2": 1, "3": 1}
    assert result["n_clear_with_partial_coverage"] == 1
    assert result["clear_partial_coverage_share"] == 1.0
    assert result["by_class"]["real"]["clear_partial_coverage_share"] == 1.0
    assert result["by_class"]["fake"]["clear_partial_coverage_share"] is None
    assert result["by_class"]["fake"]["flagged_by_usable_method_count"] == {
        "1": 0,
        "2": 1,
        "3": 0,
    }
    assert result["by_class"]["real"]["clear_by_usable_method_count"] == {
        "1": 1,
        "2": 0,
        "3": 0,
    }
    assert "fewer than three methods" in result["fusion_semantics"]


def test_empty_class_has_no_source_rate_and_no_false_precision():
    result = study.summarize_screening_stack([_row("fake", "one", None, None, None)])

    assert result["by_class"]["real"]["n_source_groups"] == 0
    assert result["by_class"]["real"]["macro_source_flag_yield"] is None
    assert result["by_class"]["fake"]["macro_source_flag_yield"] == 0.0
    assert result["classification_decided"]["accuracy"] is None


def test_paired_scores_never_compare_models_on_different_frames():
    flagged, clear = "suspicious_indication", "no_indication"
    rows = [
        _row("real", "shared", clear, clear, clear),
        _row("fake", "shared", clear, flagged, flagged),
        _row("fake", "other", flagged, "not_applicable", flagged),
    ]
    result = study.summarize_paired_scores(rows)

    assert result["n_input_by_class"] == {"real": 1, "fake": 2}
    assert result["n_eligible_by_class"] == {"real": 1, "fake": 1}
    assert result["n_ineligible_by_method"] == {
        "deepfake_ml": 0,
        "deepfake_screen": 1,
        "deepfake_ensemble": 0,
    }
    assert result["roc_auc"] == {
        "deepfake_ml": 0.5,
        "deepfake_screen": 1.0,
        "deepfake_ensemble": 1.0,
    }
    result_no_pair = study.summarize_paired_scores(rows[:1])
    assert all(value is None for value in result_no_pair["roc_auc"].values())
