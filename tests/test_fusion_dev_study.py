"""Contract tests for ``imageguard.evaluation.fusion_dev_study``.

Written against the controller-fixed API contract
(``plans/261128-1935-deepfake-onnx-comparison/vibe-work/fusion-api-contract.md``),
not against any particular implementation. Conventions under test: labels are
bool (True = fake, False = real), verdict strings are lowercase (e.g.
'suspicious_indication'), decisions are one of 'flagged' | 'not_flagged' |
'abstained' | 'unavailable'.
"""

from __future__ import annotations

import pytest

from imageguard.evaluation.fusion_dev_study import (
    cluster_bootstrap,
    evaluate_candidates,
    group_kfold_indices,
    load_member_rows,
    partial_auc,
    replay_candidate,
    tpr_at_fpr_cap,
    weighted_mean_fusion,
)

MEMBERS = ("deepfake_cues", "deepfake_ml", "deepfake_screen")
DECISION_VALUES = {"flagged", "not_flagged", "abstained", "unavailable"}


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _report_sample(sample_id, label, group, scores=None, verdicts=None):
    """One entry of a deepfake-ensemble-study-v2 report's ``samples`` list."""
    scores = scores or {}
    verdicts = verdicts or {}
    detectors = {}
    for key in MEMBERS:
        detectors[key] = {
            "score": scores.get(key),
            "verdict": verdicts.get(key),
            "exclusion_reason": None if scores.get(key) is not None else "invalid_score",
            "runtime_decision": "flagged" if scores.get(key) is not None else "unavailable",
        }
    detectors["deepfake_ensemble"] = {
        "score": None,
        "verdict": None,
        "exclusion_reason": "not_a_member",
        "runtime_decision": "unavailable",
    }
    return {
        "id": sample_id,
        "label": label,
        "source_group": group,
        "split": "dev",
        "detectors": detectors,
    }


def _report(samples, protocol="deepfake-ensemble-study-v2"):
    return {"protocol": protocol, "split": "dev", "samples": samples}


def _row(row_id, label, group, scores=None, verdicts=None):
    """A row shaped like the output of ``load_member_rows``."""
    merged_scores = {key: None for key in MEMBERS}
    merged_scores.update(scores or {})
    merged_verdicts = {key: None for key in MEMBERS}
    merged_verdicts.update(verdicts or {})
    return {
        "id": row_id,
        "label": label,
        "source_group": group,
        "scores": merged_scores,
        "verdicts": merged_verdicts,
    }


def _spec(**overrides):
    spec = {
        "name": "candidate",
        "members": MEMBERS,
        "weights": {"deepfake_cues": 1.0, "deepfake_ml": 1.0, "deepfake_screen": 1.0},
        "min_members": 2,
        "fake_thresh": 0.7,
        "real_thresh": 0.3,
        "promotion": False,
    }
    spec.update(overrides)
    return spec


# ---------------------------------------------------------------------------
# load_member_rows
# ---------------------------------------------------------------------------


def test_load_member_rows_extracts_three_member_keys():
    study = _report(
        [
            _report_sample(
                "a",
                "fake",
                "g1",
                scores={"deepfake_cues": 0.9, "deepfake_ml": None, "deepfake_screen": 0.2},
                verdicts={
                    "deepfake_cues": "suspicious_indication",
                    "deepfake_ml": None,
                    "deepfake_screen": "no_indication",
                },
            ),
            _report_sample("b", "real", "g2", scores={"deepfake_cues": 0.1}),
        ]
    )
    rows = load_member_rows(study)
    assert len(rows) == 2
    first, second = rows
    assert first["id"] == "a"
    assert bool(first["label"]) is True  # fake -> True
    assert first["source_group"] == "g1"
    assert set(first["scores"]) == set(MEMBERS)
    assert set(first["verdicts"]) == set(MEMBERS)
    assert first["scores"]["deepfake_cues"] == pytest.approx(0.9)
    assert first["scores"]["deepfake_ml"] is None
    assert first["scores"]["deepfake_screen"] == pytest.approx(0.2)
    assert first["verdicts"]["deepfake_cues"] == "suspicious_indication"
    assert first["verdicts"]["deepfake_ml"] is None
    assert first["verdicts"]["deepfake_screen"] == "no_indication"
    assert bool(second["label"]) is False  # real -> False
    assert second["scores"]["deepfake_ml"] is None
    assert second["verdicts"]["deepfake_cues"] is None


def test_load_member_rows_empty_samples_returns_empty_list():
    assert load_member_rows(_report([])) == []


def test_load_member_rows_rejects_wrong_protocol():
    with pytest.raises(ValueError):
        load_member_rows(_report([], protocol="deepfake-ensemble-study-v1"))
    with pytest.raises(ValueError):
        load_member_rows(_report([], protocol="something-else"))


def test_load_member_rows_rejects_missing_protocol_or_samples():
    with pytest.raises(ValueError):
        load_member_rows({"samples": []})
    with pytest.raises(ValueError):
        load_member_rows({"protocol": "deepfake-ensemble-study-v2"})


def test_load_member_rows_rejects_non_dict_input():
    with pytest.raises(TypeError):
        load_member_rows("not-a-dict")
    with pytest.raises(TypeError):
        load_member_rows(["not", "a", "dict"])


def test_load_member_rows_rejects_unknown_label():
    study = _report([_report_sample("x", "unknown", "g", scores={}, verdicts={})])
    with pytest.raises(ValueError):
        load_member_rows(study)


# ---------------------------------------------------------------------------
# group_kfold_indices
# ---------------------------------------------------------------------------


def test_group_kfold_covers_every_row_once_and_never_mixes_groups():
    groups = ["a", "a", "b", "b", "c", "c", "d", "d"]
    folds = group_kfold_indices(groups, 2, seed=0)
    assert len(folds) == 2
    all_idx = set(range(len(groups)))
    seen_val = []
    for train_idx, val_idx in folds:
        assert isinstance(train_idx, list) and isinstance(val_idx, list)
        assert all(isinstance(i, int) and not isinstance(i, bool) for i in train_idx + val_idx)
        assert set(train_idx).isdisjoint(val_idx)
        assert set(train_idx) | set(val_idx) == all_idx
        train_groups = {groups[i] for i in train_idx}
        val_groups = {groups[i] for i in val_idx}
        assert train_groups.isdisjoint(val_groups), "a group appears on both sides of a fold"
        seen_val.extend(val_idx)
    assert sorted(seen_val) == list(range(len(groups))), "each row must land in exactly one val fold"
    # balanced as much as group granularity allows: 4 equal groups into 2 folds
    assert sorted(len(val) for _, val in folds) == [4, 4]


def test_group_kfold_is_deterministic_for_a_fixed_seed():
    groups = [f"g{i % 5}" for i in range(20)]
    assert group_kfold_indices(groups, 5, seed=42) == group_kfold_indices(groups, 5, seed=42)
    assert group_kfold_indices(groups, 3, seed=0) == group_kfold_indices(groups, 3, seed=0)


def test_group_kfold_leave_one_group_out_when_folds_equal_group_count():
    groups = ["a", "a", "b", "c", "c", "c"]
    folds = group_kfold_indices(groups, 3, seed=1)
    assert len(folds) == 3
    val_groups = sorted({groups[i] for _, val in folds for i in val})
    assert val_groups == ["a", "b", "c"]
    for train_idx, val_idx in folds:
        assert val_idx, "val fold must not be empty when n_folds <= n_groups"


def test_group_kfold_rejects_invalid_fold_counts():
    with pytest.raises(ValueError):
        group_kfold_indices(["a", "b"], 1, seed=0)  # fewer than 2 folds
    with pytest.raises(ValueError):
        group_kfold_indices(["a", "b"], 3, seed=0)  # more folds than groups
    with pytest.raises(ValueError):
        group_kfold_indices([], 2, seed=0)  # empty input
    with pytest.raises(ValueError):
        group_kfold_indices(["a", "a", "a"], 2, seed=0)  # single group cannot split


# ---------------------------------------------------------------------------
# weighted_mean_fusion
# ---------------------------------------------------------------------------


def test_weighted_mean_fusion_known_arithmetic():
    scores = {"a": 0.8, "b": 0.4}
    assert weighted_mean_fusion(scores, {"a": 1.0, "b": 1.0}, min_members=2) == pytest.approx(0.6)
    assert weighted_mean_fusion(scores, {"a": 3.0, "b": 1.0}, min_members=2) == pytest.approx(0.7)
    assert weighted_mean_fusion({"a": 0.8}, {"a": 2.0}, min_members=1) == pytest.approx(0.8)
    assert weighted_mean_fusion({"a": 0.0}, {"a": 1.0}, min_members=1) == pytest.approx(0.0)


def test_weighted_mean_fusion_min_members_edge():
    scores = {"a": 0.8, "b": None}
    assert weighted_mean_fusion(scores, {"a": 1.0, "b": 1.0}, min_members=2) is None
    assert weighted_mean_fusion(scores, {"a": 1.0, "b": 1.0}, min_members=1) == pytest.approx(0.8)
    assert weighted_mean_fusion({"a": None, "b": None}, {"a": 1.0, "b": 1.0}, min_members=1) is None
    assert weighted_mean_fusion({}, {}, min_members=1) is None
    assert weighted_mean_fusion({}, {}, min_members=0) is None  # nothing usable -> no mean


def test_weighted_mean_fusion_ignores_members_without_positive_weight():
    assert weighted_mean_fusion({"a": 0.8, "b": 0.0}, {"a": 1.0, "b": 0.0}, min_members=1) == pytest.approx(0.8)
    # zero-weight member does not count toward min_members
    assert weighted_mean_fusion({"a": 0.8, "b": 0.0}, {"a": 1.0, "b": 0.0}, min_members=2) is None
    # member missing from weights is treated as weight 0
    assert weighted_mean_fusion({"a": 0.8, "b": 0.2}, {"a": 1.0}, min_members=1) == pytest.approx(0.8)
    assert weighted_mean_fusion({"a": 0.8, "b": 0.2}, {"a": 1.0}, min_members=2) is None
    # negative weights are not positive -> excluded
    assert weighted_mean_fusion({"a": 0.8, "b": 0.2}, {"a": 1.0, "b": -1.0}, min_members=2) is None


# ---------------------------------------------------------------------------
# replay_candidate
# ---------------------------------------------------------------------------


def test_replay_candidate_hand_computed_decisions_in_row_order():
    rows = [
        _row("r1", True, "g1", scores={"deepfake_cues": 0.75, "deepfake_ml": 0.75}),
        _row("r2", False, "g1", scores={"deepfake_cues": 0.25, "deepfake_ml": 0.25}),
        _row("r3", True, "g2", scores={"deepfake_cues": 0.5, "deepfake_ml": 0.5}),
        _row("r4", False, "g2"),  # all scores None
        _row("r5", True, "g3", scores={"deepfake_cues": 0.9}),  # 1 available < min_members 2
    ]
    decisions = replay_candidate(rows, _spec())
    assert decisions == ["flagged", "not_flagged", "abstained", "unavailable", "unavailable"]
    assert set(decisions) <= DECISION_VALUES
    assert decisions == replay_candidate(rows, _spec())  # deterministic


def test_replay_candidate_threshold_boundaries_are_inclusive():
    spec = _spec(
        members=("deepfake_screen",),
        weights={"deepfake_screen": 1.0},
        min_members=1,
        fake_thresh=0.7,
        real_thresh=0.3,
    )
    rows = [
        _row("hi", True, "g", scores={"deepfake_screen": 0.7}),
        _row("lo", False, "g", scores={"deepfake_screen": 0.3}),
        _row("mid", True, "g", scores={"deepfake_screen": 0.5}),
    ]
    assert replay_candidate(rows, spec) == ["flagged", "not_flagged", "abstained"]


def test_replay_candidate_equal_thresholds_have_no_abstain_band():
    spec = _spec(
        members=("deepfake_screen",),
        weights={"deepfake_screen": 1.0},
        min_members=1,
        fake_thresh=0.5,
        real_thresh=0.5,
    )
    rows = [
        _row("a", True, "g", scores={"deepfake_screen": 0.5}),
        _row("b", False, "g", scores={"deepfake_screen": 0.25}),
    ]
    assert replay_candidate(rows, spec) == ["flagged", "not_flagged"]


def _promotion_rows():
    return [
        _row(
            "low",
            True,
            "g1",
            scores={"deepfake_cues": 0.25, "deepfake_ml": 0.25},
            verdicts={"deepfake_ml": "suspicious_indication"},
        ),
        _row(
            "band",
            True,
            "g1",
            scores={"deepfake_cues": 0.5, "deepfake_ml": 0.5},
            verdicts={"deepfake_ml": "suspicious_indication"},
        ),
        _row(
            "clear",
            False,
            "g2",
            scores={"deepfake_cues": 0.25, "deepfake_ml": 0.25},
            verdicts={"deepfake_ml": "no_indication"},
        ),
        _row(
            "novote",
            False,
            "g2",
            scores={"deepfake_cues": 0.25, "deepfake_ml": 0.25},
            verdicts={"deepfake_ml": None},
        )
    ]


def test_replay_promotion_fires_on_lowercase_ml_suspicious_verdict():
    decisions = replay_candidate(_promotion_rows(), _spec(promotion=True))
    # mean 0.25 (would be not_flagged) and mean 0.5 (would be abstained) both
    # promote to flagged; non-suspicious verdicts do not promote
    assert decisions == ["flagged", "flagged", "not_flagged", "not_flagged"]


def test_replay_without_promotion_keeps_mean_based_decision():
    decisions = replay_candidate(_promotion_rows(), _spec(promotion=False))
    assert decisions == ["not_flagged", "abstained", "not_flagged", "not_flagged"]


def test_replay_promotion_requires_members_available_at_least_min_members():
    rows = [
        _row(
            "r",
            True,
            "g",
            scores={"deepfake_cues": 0.25, "deepfake_ml": 0.25},
            verdicts={"deepfake_ml": "suspicious_indication"},
        )
    ]
    # only 2 members available, min_members=3 -> unavailable, promotion cannot rescue
    assert replay_candidate(rows, _spec(promotion=True, min_members=3)) == ["unavailable"]
    # min_members=2 satisfied -> promotion fires
    assert replay_candidate(rows, _spec(promotion=True, min_members=2)) == ["flagged"]


def test_replay_promotion_matches_lowercase_verdict_exactly():
    rows = [
        _row(
            "r",
            True,
            "g",
            scores={"deepfake_cues": 0.25, "deepfake_ml": 0.25},
            verdicts={"deepfake_ml": "SUSPICIOUS_INDICATION"},  # not the lowercase contract string
        )
    ]
    assert replay_candidate(rows, _spec(promotion=True)) == ["not_flagged"]


def test_replay_member_score_override_supplies_and_replaces_scores():
    rows = [
        _row("r1", True, "g1", scores={"deepfake_cues": 0.25, "deepfake_ml": None}),
        _row("r2", True, "g1", scores={"deepfake_cues": 0.25, "deepfake_ml": None}),
        _row("r3", False, "g2", scores={"deepfake_cues": 0.25, "deepfake_ml": 0.1}),
    ]
    spec = _spec(
        members=("deepfake_cues", "deepfake_ml"),
        weights={"deepfake_cues": 1.0, "deepfake_ml": 1.0},
        min_members=2,
        member_score_override={"r1": {"deepfake_ml": 0.95}, "r3": {"deepfake_ml": 0.95}},
    )
    decisions = replay_candidate(rows, spec)
    # r1: override supplies the missing ml score -> mean (0.25+0.95)/2 = 0.6 -> abstained
    # r2: no override -> only 1 member available -> unavailable
    # r3: override replaces 0.1 -> mean 0.6 -> abstained (would be not_flagged without)
    assert decisions == ["abstained", "unavailable", "abstained"]


def test_replay_member_score_override_none_or_empty_matches_absent():
    rows = [_row("r1", True, "g", scores={"deepfake_cues": 0.75, "deepfake_ml": 0.75})]
    base = replay_candidate(rows, _spec())
    assert replay_candidate(rows, _spec(member_score_override=None)) == base
    assert replay_candidate(rows, _spec(member_score_override={})) == base


def test_replay_zero_weights_lead_to_unavailable():
    rows = [_row("r", True, "g", scores={"deepfake_cues": 0.9, "deepfake_ml": 0.9})]
    spec = _spec(weights={"deepfake_cues": 0.0, "deepfake_ml": 0.0, "deepfake_screen": 0.0})
    assert replay_candidate(rows, spec) == ["unavailable"]


def test_replay_empty_rows_returns_empty_list():
    assert replay_candidate([], _spec()) == []


def test_replay_rejects_invalid_specs():
    rows = [_row("r", True, "g", scores={"deepfake_cues": 0.9, "deepfake_ml": 0.9})]
    missing_members = _spec()
    del missing_members["members"]
    with pytest.raises(ValueError):
        replay_candidate(rows, missing_members)
    with pytest.raises(ValueError):
        replay_candidate(rows, _spec(fake_thresh=0.2, real_thresh=0.8))  # inverted thresholds


# ---------------------------------------------------------------------------
# tpr_at_fpr_cap
# ---------------------------------------------------------------------------


def test_tpr_at_fpr_cap_excludes_abstained_unavailable_from_decided_but_not_from_yields():
    decisions = ["flagged", "not_flagged", "abstained", "unavailable", "flagged", "not_flagged"]
    labels = [True, True, False, False, False, True]
    result = tpr_at_fpr_cap(decisions, labels, fpr_cap=0.5)
    for key in (
        "tpr",
        "fpr",
        "n_decided",
        "n_abstained",
        "n_unavailable",
        "meets_cap",
        "flag_yield_fake",
        "flag_yield_real",
    ):
        assert key in result
    assert result["n_decided"] == 4
    assert result["n_abstained"] == 1
    assert result["n_unavailable"] == 1
    # decided rows are 0,1,4,5 -> tp=1 (row0), fn=2 (rows 1,5), fp=1 (row4), tn=0
    assert result["tpr"] == pytest.approx(1 / 3)
    assert result["fpr"] == pytest.approx(1.0)
    assert result["meets_cap"] is False
    # yields use the FULL class denominator (all 3 fakes / all 3 reals)
    assert result["flag_yield_fake"] == pytest.approx(1 / 3)
    assert result["flag_yield_real"] == pytest.approx(1 / 3)
    assert tpr_at_fpr_cap(decisions, labels, fpr_cap=1.0)["meets_cap"] is True


def test_tpr_at_fpr_cap_perfect_decisions():
    result = tpr_at_fpr_cap(["flagged", "not_flagged"], [True, False], fpr_cap=0.1)
    assert result["tpr"] == pytest.approx(1.0)
    assert result["fpr"] == pytest.approx(0.0)
    assert result["meets_cap"] is True
    assert result["flag_yield_fake"] == pytest.approx(1.0)
    assert result["flag_yield_real"] == pytest.approx(0.0)
    assert result["n_decided"] == 2
    assert result["n_abstained"] == 0
    assert result["n_unavailable"] == 0


def test_tpr_at_fpr_cap_zero_cap_is_reached_only_without_false_flags():
    result = tpr_at_fpr_cap(["flagged", "not_flagged"], [False, True], fpr_cap=0.0)
    assert result["fpr"] == pytest.approx(1.0)
    assert result["meets_cap"] is False


def test_tpr_at_fpr_cap_single_class():
    result = tpr_at_fpr_cap(["flagged", "not_flagged", "abstained"], [True, True, True], fpr_cap=0.5)
    assert result["tpr"] == pytest.approx(0.5)  # only decided fakes count
    assert result["n_decided"] == 2
    assert result["n_abstained"] == 1
    assert result["flag_yield_fake"] == pytest.approx(1 / 3)
    assert result["fpr"] in (None, 0.0)  # no decided reals
    assert result["flag_yield_real"] in (None, 0.0)  # no reals at all


def test_tpr_at_fpr_cap_empty_inputs_do_not_crash():
    result = tpr_at_fpr_cap([], [], fpr_cap=0.5)
    assert result["n_decided"] == 0
    assert result["n_abstained"] == 0
    assert result["n_unavailable"] == 0


def test_tpr_at_fpr_cap_validates_inputs():
    with pytest.raises(ValueError):
        tpr_at_fpr_cap(["flagged"], [True, False], fpr_cap=0.5)  # length mismatch
    with pytest.raises(ValueError):
        tpr_at_fpr_cap(["maybe"], [True], fpr_cap=0.5)  # unknown decision string
    with pytest.raises(ValueError):
        tpr_at_fpr_cap([], [], fpr_cap=-0.1)
    with pytest.raises(ValueError):
        tpr_at_fpr_cap([], [], fpr_cap=1.5)


# ---------------------------------------------------------------------------
# partial_auc
# ---------------------------------------------------------------------------


def test_partial_auc_hand_computed_trapezoid():
    scores = [0.9, 0.8, 0.2, 0.1]
    labels = [True, False, True, False]
    # full ROC: (0,0)->(0,0.5)->(0.5,0.5)->(0.5,1)->(1,1): area 0.75
    assert partial_auc(scores, labels, 1.0) == pytest.approx(0.75)
    # partial over FPR in [0, 0.5]: area 0.25 / 0.5 = 0.5
    assert partial_auc(scores, labels, 0.5) == pytest.approx(0.5)


def test_partial_auc_perfect_ranking_is_one_and_reversed_is_zero():
    scores = [0.9, 0.8, 0.2, 0.1]
    assert partial_auc(scores, [True, True, False, False], 0.5) == pytest.approx(1.0)
    assert partial_auc(scores, [True, True, False, False], 1.0) == pytest.approx(1.0)
    assert partial_auc(scores, [False, False, True, True], 0.5) == pytest.approx(0.0)
    assert partial_auc(scores, [False, False, True, True], 1.0) == pytest.approx(0.0)


def test_partial_auc_none_when_class_missing_or_scores_insufficient():
    assert partial_auc([None, None], [True, False], 0.5) is None  # all-None scores
    assert partial_auc([0.9, 0.1], [True, True], 0.5) is None  # single class
    assert partial_auc([0.9, 0.1], [False, False], 0.5) is None  # single class
    assert partial_auc([0.5, None, None], [True, False, False], 0.5) is None  # too few usable
    # None scores are dropped from the ranking, the rest still ranks perfectly
    assert partial_auc([0.9, None, 0.1], [True, True, False], 0.5) == pytest.approx(1.0)


def test_partial_auc_validates_inputs():
    with pytest.raises(ValueError):
        partial_auc([0.1], [True, False], 0.5)  # length mismatch
    with pytest.raises(ValueError):
        partial_auc([], [], 0.0)  # fpr_max must be > 0
    with pytest.raises(ValueError):
        partial_auc([], [], 1.5)  # fpr_max must be <= 1


# ---------------------------------------------------------------------------
# cluster_bootstrap
# ---------------------------------------------------------------------------


def _boot_rows():
    rows = []
    for group in ("g1", "g2", "g3"):
        rows.append(_row(f"{group}-f1", True, group, scores={"deepfake_screen": 0.9}))
        rows.append(_row(f"{group}-f2", True, group, scores={"deepfake_screen": 0.8}))
    for group in ("g4", "g5", "g6"):
        rows.append(_row(f"{group}-r1", False, group, scores={"deepfake_screen": 0.1}))
        rows.append(_row(f"{group}-r2", False, group, scores={"deepfake_screen": 0.2}))
    return rows


def test_cluster_bootstrap_deterministic_and_well_formed():
    rows = _boot_rows()
    labels = [row["label"] for row in rows]
    dec_a = ["flagged" if row["scores"]["deepfake_screen"] >= 0.5 else "not_flagged" for row in rows]
    dec_b = ["not_flagged"] * len(rows)
    first = cluster_bootstrap(rows, dec_a, dec_b, labels, n_boot=100, seed=3, fpr_cap=0.2)
    second = cluster_bootstrap(rows, dec_a, dec_b, labels, n_boot=100, seed=3, fpr_cap=0.2)
    assert first == second  # deterministic for a fixed seed
    assert first["n_boot"] == 100
    for key in ("tpr_diff_ci95", "fpr_diff_ci95"):
        lo, hi = first[key]
        assert lo <= hi
    assert 0.0 <= first["prob_a_beats_b_tpr"] <= 1.0
    # a flags every fake, b flags none -> a beats b on TPR in most replicates
    assert first["prob_a_beats_b_tpr"] > 0.5


def test_cluster_bootstrap_identical_decisions_give_zero_diffs():
    rows = _boot_rows()
    labels = [row["label"] for row in rows]
    dec = ["flagged" if i % 2 else "not_flagged" for i in range(len(rows))]
    result = cluster_bootstrap(rows, dec, list(dec), labels, n_boot=50, seed=0, fpr_cap=0.5)
    assert result["tpr_diff_ci95"] == [0.0, 0.0]
    assert result["fpr_diff_ci95"] == [0.0, 0.0]
    assert 0.0 <= result["prob_a_beats_b_tpr"] <= 1.0


def test_cluster_bootstrap_validates_inputs():
    rows = _boot_rows()
    labels = [row["label"] for row in rows]
    dec = ["flagged"] * len(rows)
    with pytest.raises(ValueError):
        cluster_bootstrap(rows, dec[:-1], dec, labels, n_boot=10, seed=0, fpr_cap=0.5)
    with pytest.raises(ValueError):
        cluster_bootstrap(rows, dec, dec, labels[:-1], n_boot=10, seed=0, fpr_cap=0.5)
    with pytest.raises(ValueError):
        cluster_bootstrap(rows, dec, dec, labels, n_boot=0, seed=0, fpr_cap=0.5)


# ---------------------------------------------------------------------------
# evaluate_candidates (end-to-end on a small synthetic fixture)
# ---------------------------------------------------------------------------


def _dev_rows():
    rows = []
    layout = [
        ("g1", True, [0.9, 0.8, 0.7]),
        ("g2", True, [0.85, 0.75, 0.6]),
        ("g3", False, [0.2, 0.15, 0.1]),
        ("g4", False, [0.3, 0.25, 0.2]),
    ]
    for group, label, screen_scores in layout:
        for index, score in enumerate(screen_scores):
            rows.append(
                _row(
                    f"{group}-{index}",
                    label,
                    group,
                    scores={
                        "deepfake_cues": score,
                        "deepfake_ml": score,
                        "deepfake_screen": score,
                    },
                    verdicts={
                        "deepfake_ml": "suspicious_indication" if label else "no_indication"
                    },
                )
            )
    return rows


def _dev_specs(rows):
    return [
        {
            "name": "ref_coc_only",
            "members": ("deepfake_screen",),
            "weights": {"deepfake_screen": 1.0},
            "min_members": 1,
            "fake_thresh": 0.5,
            "real_thresh": 0.5,
            "promotion": False,
        },
        {
            "name": "challenger_ensemble",
            "members": MEMBERS,
            "weights": {"deepfake_cues": 1.0, "deepfake_ml": 2.0, "deepfake_screen": 1.5},
            "min_members": 2,
            "fake_thresh": 0.7,
            "real_thresh": 0.3,
            "promotion": True,
            "ranking_scores": {row["id"]: row["scores"]["deepfake_ml"] for row in rows},
        },
    ]


def test_evaluate_candidates_end_to_end_is_deterministic_and_names_candidates():
    rows = _dev_rows()
    specs = _dev_specs(rows)
    first = evaluate_candidates(rows, specs, fpr_cap=0.2, n_boot=50, seed=11)
    second = evaluate_candidates(rows, specs, fpr_cap=0.2, n_boot=50, seed=11)
    assert isinstance(first, dict)
    assert first == second
    text = str(first)
    assert "ref_coc_only" in text
    assert "challenger_ensemble" in text


def test_evaluate_candidates_rejects_empty_spec_list():
    with pytest.raises(ValueError):
        evaluate_candidates(_dev_rows(), [], fpr_cap=0.2, n_boot=10, seed=0)
