"""Contract tests for ``imageguard.evaluation.deepfake_metrics`` (W2).

Conventions under test: ``1`` = fake, ``0`` = real, higher score = more fake.
sklearn is the reference for AUC, AP, TPR@FPR and the EER derived from its ROC
curve. Synthetic data only — no model, GPU, dataset or network.
"""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

try:
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
    _HAS_SKLEARN = True
except ModuleNotFoundError as exc:  # pragma: no cover - sklearn không bắt buộc trong .venv CPU app
    if exc.name != "sklearn":
        raise  # A broken installation must not silently skip the reference checks.
    average_precision_score = roc_auc_score = roc_curve = None  # type: ignore[assignment]
    _HAS_SKLEARN = False

_NEED_SKLEARN = pytest.mark.skipif(
    not _HAS_SKLEARN, reason="scikit-learn not installed in this environment"
)

from imageguard.evaluation.deepfake_metrics import (
    aggregate_video_scores,
    apply_temperature,
    assert_disjoint_splits,
    auc_rank,
    average_precision,
    cluster_bootstrap_ci,
    eer,
    expected_calibration_error,
    fit_temperature,
    summarize_second_opinion,
    tpr_at_fpr,
)
from scripts.eval_sbi_detector import auc_rank as eval_auc_rank
from scripts.eval_sbi_detector import summarize


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _sklearn_tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, target: float) -> float:
    """Best empirical TPR among ROC points with FPR <= target (sklearn grid)."""
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    valid = np.flatnonzero(fpr <= target)
    return float(tpr[valid[-1]])


def _sklearn_eer(labels: np.ndarray, scores: np.ndarray) -> float:
    """EER obtained by linear interpolation of sklearn's ROC curve."""
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    gap = fpr + tpr - 1.0
    i = int(np.argmax(gap >= 0.0))
    if i == 0:
        return float(fpr[0])
    denom = float(gap[i] - gap[i - 1])
    frac = 0.0 if denom == 0.0 else float(-gap[i - 1] / denom)
    return float(fpr[i - 1] + frac * (fpr[i] - fpr[i - 1]))


@pytest.fixture(scope="module")
def synthetic_200() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261205)
    scores = rng.normal(0.0, 1.0, 200)
    labels = (rng.random(200) < 0.5).astype(np.int64)
    assert set(labels.tolist()) == {0, 1}
    return scores, labels


# ---------------------------------------------------------------------------
# Ranking metrics vs sklearn
# ---------------------------------------------------------------------------
@_NEED_SKLEARN
def test_auc_and_ap_match_sklearn(synthetic_200: tuple[np.ndarray, np.ndarray]) -> None:
    scores, labels = synthetic_200
    assert auc_rank(scores, labels) == pytest.approx(
        roc_auc_score(labels, scores), abs=1e-12, rel=0
    )
    assert average_precision(scores, labels) == pytest.approx(
        average_precision_score(labels, scores), abs=1e-12, rel=0
    )


@_NEED_SKLEARN
def test_auc_and_ap_match_sklearn_with_ties(
    synthetic_200: tuple[np.ndarray, np.ndarray],
) -> None:
    scores, labels = synthetic_200
    tied = np.round(scores, 1)
    assert auc_rank(tied, labels) == pytest.approx(
        roc_auc_score(labels, tied), abs=1e-12, rel=0
    )
    assert average_precision(tied, labels) == pytest.approx(
        average_precision_score(labels, tied), abs=1e-12, rel=0
    )


@pytest.mark.parametrize("target", [0.01, 0.05, 0.2, 0.5])
@_NEED_SKLEARN
def test_tpr_at_fpr_matches_sklearn_roc(
    synthetic_200: tuple[np.ndarray, np.ndarray], target: float
) -> None:
    scores, labels = synthetic_200
    assert tpr_at_fpr(scores, labels, fpr=target) == pytest.approx(
        _sklearn_tpr_at_fpr(labels, scores, target), abs=1e-12, rel=0
    )


@_NEED_SKLEARN
def test_tpr_at_fpr_matches_sklearn_with_ties(
    synthetic_200: tuple[np.ndarray, np.ndarray],
) -> None:
    scores, labels = synthetic_200
    tied = np.round(scores, 1)
    assert tpr_at_fpr(tied, labels, fpr=0.05) == pytest.approx(
        _sklearn_tpr_at_fpr(labels, tied, 0.05), abs=1e-12, rel=0
    )


@_NEED_SKLEARN
def test_eer_matches_sklearn_roc(synthetic_200: tuple[np.ndarray, np.ndarray]) -> None:
    scores, labels = synthetic_200
    assert eer(scores, labels) == pytest.approx(
        _sklearn_eer(labels, scores), abs=1e-12, rel=0
    )


def test_auc_tie_is_half_and_single_class_is_nan() -> None:
    assert auc_rank([0.5, 0.5], [0, 1]) == pytest.approx(0.5)
    assert math.isnan(auc_rank([0.1, 0.2], [0, 0]))
    assert math.isnan(average_precision([0.1, 0.2], [1, 1]))
    assert math.isnan(tpr_at_fpr([0.1, 0.2], [1, 1], fpr=0.01))
    assert math.isnan(eer([0.1, 0.2], [0, 0]))


def test_zero_fpr_operating_point_is_reported_not_nan() -> None:
    # 4 real scores, 1 % budget is k=0: fakes above the max real still count.
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.35, 0.45])
    labels = np.array([0, 0, 0, 0, 1, 1])
    assert tpr_at_fpr(scores, labels, fpr=0.01) == pytest.approx(0.5)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_metrics_reject_non_finite_scores(bad: float) -> None:
    scores = np.array([0.1, bad, 0.9])
    labels = np.array([0, 0, 1])
    for fn in (auc_rank, average_precision, tpr_at_fpr, eer):
        with pytest.raises(ValueError, match="finite"):
            fn(scores, labels)


def test_metrics_reject_bad_shapes_and_labels() -> None:
    with pytest.raises(ValueError, match="length"):
        auc_rank([0.1, 0.2], [0])
    with pytest.raises(ValueError, match="one-dimensional"):
        auc_rank([[0.1], [0.2]], [0, 1])
    with pytest.raises(ValueError, match="0 .*real.*1 .*fake"):
        auc_rank([0.1, 0.2], [0, 2])
    with pytest.raises(ValueError, match="fpr"):
        tpr_at_fpr([0.1, 0.9], [0, 1], fpr=0.0)
    with pytest.raises(ValueError, match="fpr"):
        tpr_at_fpr([0.1, 0.9], [0, 1], fpr=1.0)


# ---------------------------------------------------------------------------
# Expected calibration error
# ---------------------------------------------------------------------------
def test_ece_known_bin_arithmetic() -> None:
    # All samples in bin 0: confidence .05, accuracy 1 -> ECE .95.
    assert expected_calibration_error([0.05] * 10, [1] * 10) == pytest.approx(0.95)
    # Perfectly calibrated endpoints -> 0.
    assert expected_calibration_error([0.0, 1.0], [0, 1]) == pytest.approx(0.0)
    # One sample in bin 0, bin 1 and bin 9: (|0-.05| + |0-.15| + |1-.95|)/3.
    expected = (0.05 + 0.15 + 0.05) / 3
    assert expected_calibration_error([0.05, 0.15, 0.95], [0, 0, 1]) == pytest.approx(
        expected
    )


def test_ece_last_bin_includes_probability_one() -> None:
    assert expected_calibration_error([0.95, 1.0], [0, 1], n_bins=10) == pytest.approx(
        abs(0.975 - 0.5)
    )
    assert expected_calibration_error([1.0], [1]) == pytest.approx(0.0)
    assert expected_calibration_error([0.0], [0]) == pytest.approx(0.0)


def test_ece_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        expected_calibration_error([1.2, 0.5], [0, 1])
    with pytest.raises(ValueError, match="finite"):
        expected_calibration_error([np.nan, 0.5], [0, 1])
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error([0.1, 0.9], [0, 1], n_bins=0)
    with pytest.raises(ValueError, match="n_bins"):
        expected_calibration_error([0.1, 0.9], [0, 1], n_bins=True)


# ---------------------------------------------------------------------------
# Temperature scaling
# ---------------------------------------------------------------------------
def test_temperature_fit_reduces_ece_on_overconfident_scores() -> None:
    rng = np.random.default_rng(7)
    logits = rng.normal(0.0, 2.0, size=5000)
    labels = (rng.random(5000) < _sigmoid(logits / 2.5)).astype(np.int64)
    raw = _sigmoid(logits)
    temperature = fit_temperature(logits, labels)
    calibrated = apply_temperature(logits, temperature)
    ece_raw = expected_calibration_error(raw, labels)
    ece_calibrated = expected_calibration_error(calibrated, labels)
    assert 1.5 < temperature < 4.0
    assert ece_calibrated < ece_raw * 0.5
    assert ece_calibrated < ece_raw - 0.05
    # Deterministic fit.
    assert temperature == fit_temperature(logits, labels)


def test_apply_temperature_formula_and_validation() -> None:
    logits = np.array([-2.0, 0.0, 2.0])
    np.testing.assert_allclose(apply_temperature(logits, 1.0), _sigmoid(logits))
    assert apply_temperature(logits, 2.0)[1] == pytest.approx(0.5)
    cooled = apply_temperature(logits, 4.0)
    assert np.all(np.diff(cooled) > 0)
    # Cooling pulls probabilities towards 0.5.
    assert abs(cooled[0] - 0.5) < abs(_sigmoid(logits)[0] - 0.5)
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            apply_temperature(logits, bad)
    with pytest.raises(ValueError, match="finite"):
        apply_temperature([np.nan], 1.0)


def test_temperature_degenerate_inputs_stay_finite_positive() -> None:
    rng = np.random.default_rng(11)
    logits = rng.normal(size=20)
    # One class: temperature is not identifiable -> neutral 1.0.
    assert fit_temperature(logits, np.ones(20, dtype=int)) == 1.0
    assert fit_temperature(logits, np.zeros(20, dtype=int)) == 1.0
    # Constant logits: no ranking information -> neutral 1.0.
    labels = (np.arange(20) % 2).astype(int)
    assert fit_temperature(np.zeros(20), labels) == 1.0
    # Tiny two-point problem still yields a finite positive temperature.
    tiny = fit_temperature([-1.0, 1.0], [0, 1])
    assert math.isfinite(tiny) and tiny > 0.0
    with pytest.raises(ValueError, match="empty"):
        fit_temperature([], [])


def test_temperature_fallback_without_scipy(monkeypatch: pytest.MonkeyPatch) -> None:
    """The deterministic grid/golden-section path must agree with LBFGS."""
    rng = np.random.default_rng(17)
    logits = rng.normal(0.0, 2.0, size=2000)
    labels = (rng.random(2000) < _sigmoid(logits / 3.0)).astype(int)
    with_scipy = fit_temperature(logits, labels)

    fake_opt = types.ModuleType("scipy.optimize")
    calls: list[int] = []

    def _boom(*_args, **_kwargs):
        calls.append(1)
        raise RuntimeError("scipy disabled for this test")

    fake_opt.minimize = _boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "scipy.optimize", fake_opt)
    without_scipy = fit_temperature(logits, labels)
    assert calls, "fallback test did not reach the disabled scipy optimizer"
    assert math.isfinite(without_scipy) and without_scipy > 0.0
    assert without_scipy == pytest.approx(with_scipy, rel=0.02)


# ---------------------------------------------------------------------------
# Cluster bootstrap
# ---------------------------------------------------------------------------
def test_cluster_bootstrap_ci_reproducible_and_brackets_estimate() -> None:
    rng = np.random.default_rng(3)
    n_clusters, per_cluster = 16, 6
    cluster_ids = np.repeat(np.arange(n_clusters), per_cluster)
    cluster_effect = rng.normal(0.0, 0.5, n_clusters)[cluster_ids]
    scores = np.clip(0.5 + cluster_effect + rng.normal(0.0, 0.1, len(cluster_ids)), 0, 1)
    labels = np.tile(np.array([0, 1] * (per_cluster // 2)), n_clusters)
    lo, hi = cluster_bootstrap_ci(scores, labels, cluster_ids, auc_rank, n=300, seed=9)
    assert math.isfinite(lo) and math.isfinite(hi)
    assert 0.0 <= lo <= hi <= 1.0
    assert (lo, hi) == cluster_bootstrap_ci(
        scores, labels, cluster_ids, auc_rank, n=300, seed=9
    )


def test_cluster_bootstrap_skips_degenerate_resamples_and_bad_metrics() -> None:
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    labels = np.array([0, 0, 1, 1])
    clusters = np.array(["a", "a", "b", "b"])
    lo, hi = cluster_bootstrap_ci(scores, labels, clusters, auc_rank, n=200, seed=1)
    assert math.isfinite(lo) and math.isfinite(hi)
    # One cluster only: nothing to resample.
    lo, hi = cluster_bootstrap_ci(scores, labels, ["a"] * 4, auc_rank, n=10)
    assert math.isnan(lo) and math.isnan(hi)
    # Every resample is degenerate for a metric that always returns nan.
    lo, hi = cluster_bootstrap_ci(
        scores, labels, clusters, lambda _s, _y: float("nan"), n=20
    )
    assert math.isnan(lo) and math.isnan(hi)
    with pytest.raises(ValueError, match="length"):
        cluster_bootstrap_ci(scores, labels, ["a", "b"], auc_rank)
    with pytest.raises(ValueError, match="non-finite"):
        cluster_bootstrap_ci(scores, labels, [np.nan, np.nan, "a", "a"], auc_rank)


# ---------------------------------------------------------------------------
# Video aggregation
# ---------------------------------------------------------------------------
def test_aggregate_video_scores_mean_max_combined() -> None:
    assert aggregate_video_scores([1.0, 2.0, 3.0]) == {
        "mean": 2.0,
        "max": 3.0,
        "combined": 2.5,
        "n": 3,
    }
    nested = aggregate_video_scores([np.array([1.0, 2.0]), [3.0, 4.0]])
    assert nested == {"mean": 2.5, "max": 4.0, "combined": 3.25, "n": 4}
    assert aggregate_video_scores(np.array([[1.0, 2.0], [3.0, 4.0]]))["n"] == 4


def test_aggregate_video_scores_rejects_empty_and_non_finite() -> None:
    with pytest.raises(ValueError, match="empty"):
        aggregate_video_scores([])
    with pytest.raises(ValueError, match="finite"):
        aggregate_video_scores([0.1, np.nan])
    with pytest.raises(ValueError, match="empty"):
        aggregate_video_scores([np.array([])])


# ---------------------------------------------------------------------------
# Leakage check
# ---------------------------------------------------------------------------
def test_assert_disjoint_splits_passes() -> None:
    assert assert_disjoint_splits(["v1", "v2"], ["v3"], ["v4", "v5"]) is None
    assert assert_disjoint_splits([], [], []) is None


def test_assert_disjoint_splits_reports_offending_ids() -> None:
    with pytest.raises(ValueError) as excinfo:
        assert_disjoint_splits(["v1", "v2"], ["v2"], ["v1", "v3"])
    message = str(excinfo.value)
    assert "train/val" in message and "v2" in message
    assert "train/test" in message and "v1" in message
    assert "val/test" not in message


# ---------------------------------------------------------------------------
# Second opinion (reporting only)
# ---------------------------------------------------------------------------
def test_summarize_second_opinion_known_values() -> None:
    primary = {"a": 0.9, "b": 0.1, "c": 0.4, "d": None, "e": 0.8}
    secondary = {"a": 0.8, "b": 0.2, "c": 0.6, "d": 0.3, "f": 0.1}
    out = summarize_second_opinion(primary, secondary)
    assert out["n"] == 3  # d has None on the primary side
    assert out["agreement"] == pytest.approx(2 / 3)
    assert out["mean_abs_diff"] == pytest.approx((0.1 + 0.1 + 0.2) / 3)
    assert out["disagreements"] == ["c"]
    assert out["n_skipped_none"] == 1
    assert out["n_missing_primary"] == 1
    assert out["n_missing_secondary"] == 1


def test_summarize_second_opinion_edge_cases() -> None:
    empty = summarize_second_opinion({"a": 0.9}, {"b": 0.1})
    assert empty["n"] == 0
    assert empty["agreement"] is None
    assert empty["mean_abs_diff"] is None
    assert empty["disagreements"] == []
    with pytest.raises(ValueError, match="finite"):
        summarize_second_opinion({"a": float("nan")}, {"a": 0.5})
    with pytest.raises(ValueError, match="mappings"):
        summarize_second_opinion([("a", 0.5)], {"a": 0.5})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# eval_sbi_detector.summarize integration (legacy fields preserved)
# ---------------------------------------------------------------------------
def _summarize_fixture() -> tuple[dict[str, float], dict[str, float], dict[str, str]]:
    rng = np.random.default_rng(12)
    real = {f"r{i:03d}": float(rng.beta(2, 5)) for i in range(120)}
    fake = {f"f{i:03d}": float(rng.beta(5, 2)) for i in range(120)}
    clusters = {name: f"id{i % 12}" for i, name in enumerate(real)}
    clusters.update({name: f"id{i % 12}" for i, name in enumerate(fake)})
    return real, fake, clusters


def test_summarize_keeps_legacy_fields_and_adds_metrics() -> None:
    real, fake, clusters = _summarize_fixture()
    out = summarize(real, fake, clusters, {"youden": 0.5})
    for key in (
        "n_real",
        "n_fake",
        "n_unscored_real",
        "n_unscored_fake",
        "auc",
        "real_mean",
        "fake_mean",
        "at_threshold",
        "tpr_at_bench_fpr5_oracle",
        "auc_ci95_cluster_bootstrap",
        "n_clusters",
    ):
        assert key in out, key
    for key in (
        "ap",
        "tpr_at_fpr_1pct",
        "eer",
        "ece_raw",
        "ece_calibrated",
        "ece_calibrated_insample",
        "temperature",
        "temperature_insample_fit",
        "calibration_note",
        "level",
        "ece_n_bins",
        "n_videos",
        "n_identities",
    ):
        assert key in out, key
    assert out["n_real"] == 120 and out["n_fake"] == 120
    assert out["n_identities"] == 12
    assert out["n_videos"] is None
    assert 0.0 <= out["ap"] <= 1.0
    assert 0.0 <= out["tpr_at_fpr_1pct"] <= 1.0
    assert 0.0 <= out["eer"] <= 1.0
    assert 0.0 <= out["ece_raw"] <= 1.0
    # W3-D1: không có temperature từ validation → KHÔNG được phép trình bày số
    # hiệu chuẩn; chỉ có số in-sample gắn nhãn rõ.
    assert out["temperature"] is None
    assert out["ece_calibrated"] is None
    assert math.isfinite(out["temperature_insample_fit"])
    assert out["temperature_insample_fit"] > 0.0
    assert 0.0 <= out["ece_calibrated_insample"] <= 1.0
    assert "in-sample" in out["calibration_note"]
    assert out["level"] == "image"
    assert out["ece_n_bins"] == 10
    # eval script re-exports the shared rank AUC.
    scores = [*real.values(), *fake.values()]
    labels = np.array([0] * len(real) + [1] * len(fake))
    assert eval_auc_rank(np.asarray(scores), labels) == pytest.approx(
        auc_rank(np.asarray(scores), labels)
    )
    json.dumps(out, allow_nan=True)  # report payload stays JSON-serializable


def test_summarize_counts_videos_when_mapping_given() -> None:
    real, fake, clusters = _summarize_fixture()
    videos = {name: f"video{i % 8}" for i, name in enumerate(real)}
    videos.update({name: f"video{i % 8}" for i, name in enumerate(fake)})
    out = summarize(real, fake, clusters, {}, videos=videos)
    assert out["n_videos"] == 8


def test_summarize_uses_validation_temperature_without_refitting(monkeypatch) -> None:
    """W3-D1: temperature từ val phải dùng nguyên trạng, KHÔNG fit lại in-sample.

    ``_temperature_scaled_probs`` bị thay bằng hàm raise: nếu code còn fit trên
    chính split đang chấm thì test này fail ngay.
    """
    import scripts.eval_sbi_detector as ev

    def _must_not_fit(*_a, **_k):  # pragma: no cover - không bao giờ được gọi
        raise AssertionError("fit_temperature chạy in-sample dù đã truyền temperature val")

    monkeypatch.setattr(ev, "_temperature_scaled_probs", _must_not_fit)
    real, fake, clusters = _summarize_fixture()
    out = summarize(real, fake, clusters, {}, temperature=1.7, level="video")
    assert out["temperature"] == 1.7
    assert 0.0 <= out["ece_calibrated"] <= 1.0
    assert out["ece_calibrated_insample"] is None
    assert out["temperature_insample_fit"] is None
    assert out["level"] == "video"
    assert "validation" in out["calibration_note"]
    json.dumps(out, allow_nan=False)


def test_summarize_empty_input_keeps_schema() -> None:
    out = summarize({}, {}, {}, {})
    assert out["n_real"] == 0 and out["n_fake"] == 0
    assert out["n_identities"] == 0
    assert out["ap"] is None and out["temperature"] is None
    assert math.isnan(out["auc"])  # legacy behavior for empty input


def test_notebook_is_valid_and_has_cpu_smoke_mode() -> None:
    path = Path(__file__).resolve().parents[1] / "notebooks" / "sbi_ffpp_colab.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    cells = notebook["cells"]
    assert any(cell["cell_type"] == "markdown" for cell in cells)
    source = "\n".join(
        "".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"
    )
    assert "SBI_SMOKE" in source
    assert "FFPP_ROOT" in source and "DFDC_ROOT" in source
    assert "aggregate_video_scores" in source
    assert "export_onnx" in source or "ONNX" in source


def test_verify_split_disjoint_passes_and_catches_both_leak_kinds() -> None:
    """D2: hàm nối vào ``prepare_sbi_realpool`` phải bắt rò rỉ ở CẢ hai mức."""
    from scripts.prepare_sbi_realpool import verify_split_disjoint

    names = np.array(["a", "b", "c", "d", "e", "f"])
    assign = np.array([1, 1, 2, 2, 3, 3])
    split = np.array([0, 0, 1, 1, 2, 2])
    rep = verify_split_disjoint(names, assign, split)
    assert rep["image_disjoint"] is True and rep["identity_disjoint"] is True
    assert rep["n_train"] == 2 and rep["n_val"] == 2 and rep["n_test"] == 2
    assert rep["clusters_train"] == 1 and rep["clusters_test"] == 1

    # rò rỉ mức ẢNH: 'f' xuất hiện ở cả train và test
    with pytest.raises(ValueError):
        verify_split_disjoint(names, assign, np.array([0, 0, 1, 1, 2, 0]))

    # rò rỉ mức DANH TÍNH: ảnh khác nhau nhưng 'f' cùng cụm 1 với train
    with pytest.raises(ValueError):
        verify_split_disjoint(names, np.array([1, 1, 2, 2, 3, 1]), split)


def test_real_pool_split_is_disjoint_at_image_and_identity_level() -> None:
    """Chạy trên split.json THẬT của pool CelebA-HQ (skip nếu chưa dựng)."""
    path = Path(__file__).resolve().parents[1] / "data" / "sbi_real" / "split.json"
    if not path.is_file():
        pytest.skip("data/sbi_real/split.json chưa được dựng")
    d = json.loads(path.read_text(encoding="utf-8"))
    assert_disjoint_splits(d["train"], d["val"], d["test"])
    cl = d["cluster"]
    assert_disjoint_splits(
        sorted({cl[n] for n in d["train"]}),
        sorted({cl[n] for n in d["val"]}),
        sorted({cl[n] for n in d["test"]}),
    )
    rep = d["report"]
    # rào chống rò bằng cosine phải thực sự dưới ngưỡng leak_cos
    for key in ("max_cos_train_vs_test", "max_cos_train_vs_val", "max_cos_val_vs_test"):
        assert rep[key] < rep["leak_cos"], (key, rep[key], rep["leak_cos"])
