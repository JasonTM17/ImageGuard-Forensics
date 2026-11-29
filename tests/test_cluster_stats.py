"""Cluster bootstrap CI và leave-one-group-out cho dữ liệu nhóm (clustered)."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from imageguard.evaluation.cluster_stats import (
    cluster_bootstrap_ci,
    leave_one_group_out,
)


def _diverse_groups() -> dict[str, list[float]]:
    """5 nhóm lệch nhau về giá trị lẫn kích thước để bootstrap có đa dạng."""
    return {
        "clip_a": [0.12, 0.15, 0.19],
        "clip_b": [0.41, 0.44],
        "clip_c": [0.66, 0.63, 0.60, 0.69],
        "clip_d": [0.88, 0.91],
        "clip_e": [0.02],
    }


def _recording_statistic(records: list, stats: list | None = None):
    """Ghi lại pooled values (và giá trị trả về) mỗi lần được gọi."""

    def statistic(pooled: np.ndarray) -> float:
        records.append(tuple(float(value) for value in pooled))
        value = float(np.mean(pooled))
        if stats is not None:
            stats.append(value)
        return value

    return statistic


# ---------------------------------------------------------------------------
# Định nghĩa kết quả (schema) và dtype của pooled array
# ---------------------------------------------------------------------------


def test_result_schema_matches_contract():
    result = cluster_bootstrap_ci(_diverse_groups(), np.mean, n_boot=50, seed=3)
    assert set(result) == {"ci95", "mean", "min", "max", "n_boot"}
    assert isinstance(result["ci95"], list) and len(result["ci95"]) == 2
    assert all(isinstance(bound, float) for bound in result["ci95"])
    for key in ("mean", "min", "max"):
        assert isinstance(result[key], float)
    assert isinstance(result["n_boot"], int) and result["n_boot"] == 50
    assert result["ci95"][0] <= result["ci95"][1]
    assert result["min"] <= result["ci95"][0] <= result["ci95"][1] <= result["max"]


def test_statistic_receives_flat_float64_array():
    seen: list[np.ndarray] = []

    def first_value(pooled: np.ndarray) -> float:
        seen.append(pooled)
        return float(pooled[0])

    cluster_bootstrap_ci({"a": [1, 2], "b": [3, 4]}, first_value, n_boot=3, seed=0)
    assert len(seen) == 3
    assert all(
        isinstance(pooled, np.ndarray)
        and pooled.dtype == np.float64
        and pooled.ndim == 1
        for pooled in seen
    )


# ---------------------------------------------------------------------------
# Tính quyết định (determinism)
# ---------------------------------------------------------------------------


def test_same_seed_reproduces_result_exactly():
    groups = _diverse_groups()
    first = cluster_bootstrap_ci(groups, np.mean, n_boot=250, seed=11)
    second = cluster_bootstrap_ci(groups, np.mean, n_boot=250, seed=11)
    assert first == second


def test_different_seed_changes_result():
    groups = _diverse_groups()
    first = cluster_bootstrap_ci(groups, np.mean, n_boot=500, seed=1)
    second = cluster_bootstrap_ci(groups, np.mean, n_boot=500, seed=2)
    assert first["ci95"] != second["ci95"]


def test_same_seed_resamples_identical_pools():
    pools_one: list[tuple[float, ...]] = []
    pools_two: list[tuple[float, ...]] = []
    cluster_bootstrap_ci(
        _diverse_groups(), _recording_statistic(pools_one), n_boot=40, seed=123
    )
    cluster_bootstrap_ci(
        _diverse_groups(), _recording_statistic(pools_two), n_boot=40, seed=123
    )
    assert pools_one == pools_two


def test_different_seed_resamples_different_pools():
    pools_one: list[tuple[float, ...]] = []
    pools_two: list[tuple[float, ...]] = []
    cluster_bootstrap_ci(
        _diverse_groups(), _recording_statistic(pools_one), n_boot=40, seed=123
    )
    cluster_bootstrap_ci(
        _diverse_groups(), _recording_statistic(pools_two), n_boot=40, seed=124
    )
    assert pools_one != pools_two


def test_logo_deterministic_and_order_independent():
    groups = _diverse_groups()
    assert leave_one_group_out(groups, np.mean) == leave_one_group_out(groups, np.mean)
    reordered = dict(reversed(list(groups.items())))
    assert leave_one_group_out(reordered, np.mean) == pytest.approx(
        leave_one_group_out(groups, np.mean)
    )


# ---------------------------------------------------------------------------
# Đúng đắn trên case nhỏ tính tay được
# ---------------------------------------------------------------------------


def test_constant_groups_collapse_to_point_ci():
    result = cluster_bootstrap_ci({"a": [4.0], "b": [4.0]}, np.mean, n_boot=37, seed=3)
    assert result == {
        "ci95": [4.0, 4.0],
        "mean": 4.0,
        "min": 4.0,
        "max": 4.0,
        "n_boot": 37,
    }


def test_n_boot_one_gives_degenerate_interval():
    result = cluster_bootstrap_ci(
        {"a": [2.0, 4.0], "b": [6.0]}, np.mean, n_boot=1, seed=5
    )
    assert result["n_boot"] == 1
    assert result["min"] == result["mean"] == result["max"]
    assert result["ci95"][0] == result["ci95"][1] == result["mean"]


def test_summary_stats_match_recorded_replicates():
    stats: list[float] = []
    result = cluster_bootstrap_ci(
        _diverse_groups(), _recording_statistic([], stats), n_boot=120, seed=17
    )
    assert len(stats) == 120
    assert result["min"] == pytest.approx(min(stats))
    assert result["max"] == pytest.approx(max(stats))
    assert result["mean"] == pytest.approx(float(np.mean(stats)))
    assert result["ci95"] == pytest.approx(
        np.percentile(np.asarray(stats), [2.5, 97.5]).tolist()
    )


def test_logo_mean_on_singleton_groups_is_hand_exact():
    result = leave_one_group_out({"a": [1.0], "b": [2.0], "c": [3.0]}, np.mean)
    assert result == {"a": 2.5, "b": 2.0, "c": 1.5}


def test_logo_sum_excludes_exactly_one_whole_group():
    groups = {"solo": [7.0], "pair": [10.0, 11.0], "trio": [20.0, 21.0, 22.0]}
    assert leave_one_group_out(groups, np.sum) == {
        "solo": 84.0,
        "pair": 70.0,
        "trio": 28.0,
    }


def test_logo_with_two_groups():
    result = leave_one_group_out({"a": [1.0, 3.0], "b": [7.0]}, np.mean)
    assert result == {"a": 7.0, "b": 2.0}


def test_logo_pools_drop_one_whole_group():
    groups = {"solo": [7.0], "pair": [10.0, 11.0], "trio": [20.0, 21.0, 22.0]}
    pools: list[tuple[float, ...]] = []
    result = leave_one_group_out(groups, _recording_statistic(pools))
    assert set(result) == set(groups)
    assert [len(pool) for pool in pools] == [5, 4, 3]
    assert pools[0] == (10.0, 11.0, 20.0, 21.0, 22.0)
    assert pools[1] == (7.0, 20.0, 21.0, 22.0)
    assert pools[2] == (7.0, 10.0, 11.0)


def test_numpy_array_group_values_accepted():
    result = leave_one_group_out(
        {"a": np.array([1.0, 2.0]), "b": np.array([3.0])}, np.mean
    )
    assert result == {"a": 3.0, "b": 1.5}


# ---------------------------------------------------------------------------
# Grouping semantics — giá trị của một nhóm luôn đi cùng nhau
# ---------------------------------------------------------------------------


def test_replicate_means_stay_on_whole_group_combinations():
    groups = {
        "zeros": [0.0, 0.0, 0.0, 0.0],
        "ones": [1.0, 1.0, 1.0, 1.0],
    }
    stats: list[float] = []
    cluster_bootstrap_ci(groups, _recording_statistic([], stats), n_boot=300, seed=9)
    # Chỉ tổ hợp nguyên nhóm: 2 nhóm cùng cỡ → mean chỉ có thể là 0, 0.5, 1.
    # Resample theo giá trị đơn lẻ sẽ cho ra 0.25 hay 0.75 — phải không bao giờ.
    assert set(stats) <= {0.0, 0.5, 1.0}
    assert len(set(stats)) >= 2


def test_group_values_always_move_together():
    groups = {
        "solo": [7.0],
        "pair": [10.0, 11.0],
        "trio": [20.0, 21.0, 22.0],
    }
    pools: list[tuple[float, ...]] = []
    cluster_bootstrap_ci(groups, _recording_statistic(pools), n_boot=200, seed=5)
    assert len(pools) == 200
    for pool in pools:
        counts = Counter(pool)
        # Mọi giá trị trong một nhóm xuất hiện cùng số lần (đi cùng nhau).
        assert counts[10.0] == counts[11.0]
        assert counts[20.0] == counts[21.0] == counts[22.0]
        # Mỗi replicate bốc đúng len(groups) lần bốc nhóm (có hoàn lại).
        assert counts[7.0] + counts[10.0] + counts[20.0] == 3
        # Tổng số giá trị khớp số lần nhóm được bốc nhân cỡ nhóm.
        assert len(pool) == counts[7.0] + 2 * counts[10.0] + 3 * counts[20.0]


# ---------------------------------------------------------------------------
# CI containment trên phân phối sanity
# ---------------------------------------------------------------------------


def test_ci_brackets_pooled_statistic_on_sanity_distribution():
    rng = np.random.default_rng(42)
    groups = {
        f"clip_{i:02d}": rng.normal(0.4, 0.05, size=8).tolist() for i in range(24)
    }
    result = cluster_bootstrap_ci(groups, np.mean, n_boot=2000, seed=7)
    pooled_mean = float(
        np.mean(np.concatenate([np.asarray(v) for v in groups.values()]))
    )
    low, high = result["ci95"]
    assert low < high
    assert low <= pooled_mean <= high
    assert result["min"] <= low <= high <= result["max"]


def test_ci_width_tracks_within_group_spread():
    rng = np.random.default_rng(3)
    tight = {f"g{i:02d}": rng.normal(0.5, 0.01, size=6).tolist() for i in range(16)}
    wide = {f"g{i:02d}": rng.normal(0.5, 0.20, size=6).tolist() for i in range(16)}
    tight_ci = cluster_bootstrap_ci(tight, np.mean, n_boot=1000, seed=5)["ci95"]
    wide_ci = cluster_bootstrap_ci(wide, np.mean, n_boot=1000, seed=5)["ci95"]
    assert (tight_ci[1] - tight_ci[0]) < (wide_ci[1] - wide_ci[0])


# ---------------------------------------------------------------------------
# Edge cases — validate input, không silent fallback
# ---------------------------------------------------------------------------


def test_single_group_rejected_for_bootstrap():
    with pytest.raises(ValueError, match="at least 2 groups"):
        cluster_bootstrap_ci({"only": [1.0, 2.0]}, np.mean, n_boot=10, seed=0)


def test_single_group_rejected_for_logo():
    with pytest.raises(ValueError, match="at least 2 groups"):
        leave_one_group_out({"only": [1.0, 2.0]}, np.mean)


def test_empty_mapping_rejected():
    with pytest.raises(ValueError, match="at least one group"):
        cluster_bootstrap_ci({}, np.mean, n_boot=10, seed=0)
    with pytest.raises(ValueError, match="at least one group"):
        leave_one_group_out({}, np.mean)


def test_empty_group_rejected():
    with pytest.raises(ValueError, match="has no values"):
        cluster_bootstrap_ci({"a": [1.0], "b": []}, np.mean, n_boot=10, seed=0)
    with pytest.raises(ValueError, match="has no values"):
        leave_one_group_out({"a": [1.0], "b": []}, np.mean)


def test_non_mapping_input_rejected():
    with pytest.raises(TypeError, match="mapping"):
        cluster_bootstrap_ci([("a", [1.0]), ("b", [2.0])], np.mean, n_boot=10, seed=0)
    with pytest.raises(TypeError, match="mapping"):
        leave_one_group_out([("a", [1.0]), ("b", [2.0])], np.mean)


@pytest.mark.parametrize(
    "bad_values",
    [
        [1.0, "x"],
        [1.0, None],
        [1.0, True],
        [float("nan")],
        [float("inf"), 2.0],
    ],
)
def test_invalid_group_values_rejected(bad_values):
    with pytest.raises(ValueError):
        cluster_bootstrap_ci({"a": [1.0], "b": bad_values}, np.mean, n_boot=5, seed=0)
    with pytest.raises(ValueError):
        leave_one_group_out({"a": [1.0], "b": bad_values}, np.mean)


def test_non_sequence_group_values_rejected():
    with pytest.raises(TypeError, match="sequence of floats"):
        cluster_bootstrap_ci({"a": [1.0], "b": 5.0}, np.mean, n_boot=5, seed=0)
    with pytest.raises(TypeError, match="sequence of floats"):
        leave_one_group_out({"a": [1.0], "b": "abc"}, np.mean)


@pytest.mark.parametrize("n_boot", [0, -3])
def test_non_positive_n_boot_rejected(n_boot):
    with pytest.raises(ValueError, match="n_boot must be at least 1"):
        cluster_bootstrap_ci(_diverse_groups(), np.mean, n_boot=n_boot, seed=0)


@pytest.mark.parametrize("bad_n_boot", [2.5, "10", True, None])
def test_non_integer_n_boot_rejected(bad_n_boot):
    with pytest.raises(TypeError, match="n_boot must be an integer"):
        cluster_bootstrap_ci(_diverse_groups(), np.mean, n_boot=bad_n_boot, seed=0)


def test_negative_seed_rejected():
    with pytest.raises(ValueError, match="seed must be non-negative"):
        cluster_bootstrap_ci(_diverse_groups(), np.mean, n_boot=5, seed=-1)


@pytest.mark.parametrize("bad_seed", [1.5, "7", True, None])
def test_non_integer_seed_rejected(bad_seed):
    with pytest.raises(TypeError, match="seed must be an integer"):
        cluster_bootstrap_ci(_diverse_groups(), np.mean, n_boot=5, seed=bad_seed)


def test_seed_zero_is_valid():
    result = cluster_bootstrap_ci({"a": [1.0], "b": [3.0]}, np.mean, n_boot=5, seed=0)
    assert result["n_boot"] == 5


def test_statistic_must_be_callable():
    with pytest.raises(TypeError, match="callable"):
        cluster_bootstrap_ci(_diverse_groups(), "mean", n_boot=5, seed=0)
    with pytest.raises(TypeError, match="callable"):
        leave_one_group_out(_diverse_groups(), None)


def test_statistic_returning_non_number_rejected():
    with pytest.raises(ValueError, match="must return a real number"):
        cluster_bootstrap_ci(
            {"a": [1.0], "b": [2.0]}, lambda pooled: None, n_boot=2, seed=0
        )
    with pytest.raises(ValueError, match="must return a real number"):
        leave_one_group_out({"a": [1.0], "b": [2.0]}, lambda pooled: "high")


def test_statistic_returning_non_finite_rejected():
    with pytest.raises(ValueError, match="non-finite"):
        cluster_bootstrap_ci(
            {"a": [1.0], "b": [2.0]}, lambda pooled: float("nan"), n_boot=2, seed=0
        )
    with pytest.raises(ValueError, match="non-finite"):
        leave_one_group_out({"a": [1.0], "b": [2.0]}, lambda pooled: float("inf"))
