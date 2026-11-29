"""Contract tests for ``imageguard.evaluation.fusion_calibration``.

Written against the controller-fixed API contract
(``plans/261128-1935-deepfake-onnx-comparison/vibe-work/fusion-api-contract.md``),
not against any particular implementation. Conventions under test: labels are
bool (True = fake, False = real); Platt parameters are ``(a, b)`` with
``p = sigmoid(a * score + b)``; stacked-logistic models are JSON-able dicts
with keys ``weights``/``bias``/``mean``/``std``/``n_fit``/``n_dropped``.
"""

from __future__ import annotations

import json
import math

import pytest

from imageguard.evaluation.fusion_calibration import (
    apply_stacked,
    fit_stacked_logistic,
    platt_apply,
    platt_fit,
)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


# A 2-D fixture whose label is exactly ``x + y > 0``; symmetric under feature
# swap, so the fitted direction must be (positive, positive) with w0 ~= w1.
SEP_FEATURES = [
    [2.0, 1.0],
    [1.0, 2.0],
    [3.0, -1.0],
    [-1.0, 3.0],
    [-2.0, -1.0],
    [-1.0, -2.0],
    [-3.0, 1.0],
    [1.0, -3.0],
]
SEP_LABELS = [True, True, True, True, False, False, False, False]


# ---------------------------------------------------------------------------
# platt_fit / platt_apply
# ---------------------------------------------------------------------------


def test_platt_apply_matches_sigmoid_formula_and_keeps_none():
    params = (2.0, -1.0)
    out = platt_apply([1.5, 0.0, None], params)
    assert len(out) == 3
    assert out[0] == pytest.approx(_sigmoid(2.0 * 1.5 - 1.0))
    assert out[1] == pytest.approx(_sigmoid(-1.0))
    assert out[2] is None  # None stays None
    assert platt_apply([], params) == []


def test_platt_fit_separable_data_gives_positive_slope_and_confident_probs():
    scores = [0.1, 0.2, 0.8, 0.9]
    labels = [False, False, True, True]
    a, b = platt_fit(scores, labels)
    assert a > 0
    assert platt_apply([0.9], (a, b))[0] > 0.5
    assert platt_apply([0.1], (a, b))[0] < 0.5
    # deterministic and accepts the l2 keyword
    assert platt_fit(scores, labels) == (a, b)
    a2, _ = platt_fit(scores, labels, l2=0.5)
    assert a2 > 0


def test_platt_fit_symmetric_pair_has_near_zero_intercept():
    a, b = platt_fit([-1.0, 1.0], [False, True])
    assert a > 0
    assert abs(b) < 1e-3  # symmetric problem -> intercept ~ 0
    assert platt_apply([1.0], (a, b))[0] > 0.5 > platt_apply([-1.0], (a, b))[0]


def test_platt_calibrated_scores_are_monotonic_in_the_raw_score():
    scores = [0.1, 0.2, 0.8, 0.9]
    labels = [False, False, True, True]
    a, b = platt_fit(scores, labels)
    assert a > 0
    probs = platt_apply(sorted(scores), (a, b))
    assert probs == sorted(probs), "positive slope -> non-decreasing in score"
    assert all(0.0 < p < 1.0 for p in probs)
    reversed_probs = platt_apply(sorted(scores), (-a, b))
    assert reversed_probs == sorted(reversed_probs, reverse=True), "negative slope -> non-increasing"


def test_platt_fit_validates_inputs():
    with pytest.raises(ValueError):
        platt_fit([0.1, 0.9], [True])  # length mismatch
    with pytest.raises(ValueError):
        platt_fit([], [])  # empty input


# ---------------------------------------------------------------------------
# fit_stacked_logistic / apply_stacked
# ---------------------------------------------------------------------------


def test_fit_stacked_logistic_recovers_known_linear_separator_direction():
    model = fit_stacked_logistic(SEP_FEATURES, SEP_LABELS, l2=1e-3)
    assert set(model) >= {"weights", "bias", "mean", "std", "n_fit", "n_dropped"}
    assert model["n_fit"] == 8
    assert model["n_dropped"] == 0
    assert len(model["weights"]) == 2
    assert len(model["mean"]) == 2
    assert len(model["std"]) == 2
    w = model["weights"]
    assert w[0] > 0 and w[1] > 0  # separator direction is (+, +)
    # fixture is symmetric under feature swap -> both weights ~ equal
    assert abs(w[0] - w[1]) <= 1e-3 * (abs(w[0]) + abs(w[1]) + 1.0)
    json.dumps(model)  # must be JSON-able
    hi = apply_stacked(model, [[3.0, 3.0]])[0]
    lo = apply_stacked(model, [[-3.0, -3.0]])[0]
    assert hi > 0.8
    assert lo < 0.2


def test_fit_stacked_logistic_drops_none_rows_and_reports_counts():
    features = [
        [2.0, 1.0, 5.0],
        [1.0, 2.0, 5.0],
        [-1.0, 3.0, 5.0],
        [-2.0, -1.0, 5.0],
        [-1.0, -2.0, 5.0],
        [1.0, -3.0, 5.0],
        [None, 1.0, 5.0],
        [0.0, None, 5.0],
    ]
    labels = [True, True, True, False, False, False, True, False]
    model = fit_stacked_logistic(features, labels)
    assert model["n_fit"] == 6
    assert model["n_dropped"] == 2
    assert len(model["weights"]) == 3
    # the constant third feature has std 0 -> standardization must stay finite
    assert all(math.isfinite(w) for w in model["weights"])
    assert math.isfinite(model["bias"])
    json.dumps(model)


def test_fit_stacked_logistic_requires_two_complete_rows_per_class():
    with pytest.raises(ValueError):
        # only one complete fake row
        fit_stacked_logistic([[1.0], [0.9], [-1.0], [-0.9]], [True, False, False, False])
    with pytest.raises(ValueError):
        # all fake rows dropped because of None features
        fit_stacked_logistic([[None], [None], [1.0], [-1.0]], [True, True, False, False])
    with pytest.raises(ValueError):
        fit_stacked_logistic([], [])
    with pytest.raises(ValueError):
        fit_stacked_logistic([[1.0], [-1.0]], [True])  # length mismatch
    with pytest.raises(ValueError):
        fit_stacked_logistic([[1.0, 2.0], [1.0]], [True, False])  # ragged features
    # boundary: exactly 2 complete rows per class is enough
    model = fit_stacked_logistic([[2.0], [-2.0], [1.0], [-1.0]], [True, False, True, False])
    assert model["n_fit"] == 4
    assert model["n_dropped"] == 0


def test_fit_stacked_logistic_is_deterministic():
    first = fit_stacked_logistic(SEP_FEATURES, SEP_LABELS)
    second = fit_stacked_logistic(SEP_FEATURES, SEP_LABELS)
    assert first == second


def test_apply_stacked_scores_none_when_any_feature_is_none():
    model = fit_stacked_logistic(SEP_FEATURES, SEP_LABELS)
    out = apply_stacked(model, [[1.0, None], [None, 1.0], [0.5, 0.5]])
    assert out[0] is None
    assert out[1] is None
    assert 0.0 < out[2] < 1.0
    assert apply_stacked(model, []) == []
    assert len(apply_stacked(model, SEP_FEATURES)) == len(SEP_FEATURES)
    assert all(0.0 < p < 1.0 for p in apply_stacked(model, SEP_FEATURES))
