"""Detection metrics, calibration and split hygiene for deepfake evaluation.

Pure NumPy (SciPy is used only when importable, for a deterministic L-BFGS-B
temperature fit; otherwise a deterministic bounded grid + golden-section
fallback runs). Labels: ``1`` = fake, ``0`` = real/authentic. Scores/logits are
higher-is-more-fake.

Conventions
-----------
- ``auc_rank`` is tie-aware (average ranks), matching ``sklearn.metrics.roc_auc_score``.
- ``average_precision`` uses the same step interpolation as
  ``sklearn.metrics.average_precision_score`` (no trapezoidal smoothing).
- ``tpr_at_fpr`` derives its threshold only from observed REAL scores: with
  ``k = floor(fpr * n_real)``, the threshold sits just above the
  ``(k + 1)``-th largest real score, so at most ``k`` real scores pass. A fake
  score falling in the gap just below that boundary still counts, giving the
  maximal empirical TPR under the FPR budget. Tied real scores move the
  threshold above the whole tied block (conservative). ``k = 0`` yields the
  zero-FPR operating point.
- ``eer`` interpolates the empirical ROC curve linearly at the point where
  ``FPR == 1 - TPR``.
- ``expected_calibration_error`` uses equal-width bins on ``[0, 1]``:
  bin index = ``min(floor(prob * n_bins), n_bins - 1)`` so bin 0 is
  ``[0, 1/n_bins)`` and the last bin is closed at 1.0. Confidence is the mean
  probability in the bin and accuracy is the mean label in the bin; ECE is the
  bin-size-weighted mean absolute gap.
- ``fit_temperature`` fits a single positive scalar ``T`` for
  ``p = sigmoid(logit / T)`` by minimising binary NLL (temperature scaling).
- ``cluster_bootstrap_ci`` resamples whole clusters (video/identity), never
  individual frames, and skips resamples with one class or a non-finite metric.

All public functions validate shapes, reject NaN/inf, and raise ``ValueError``
with the offending argument name. Evaluation should aggregate per video /
identity, not per randomly sampled frame: frames from one video are correlated,
so frame-level resampling understates uncertainty.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np

__all__ = [
    "aggregate_video_scores",
    "apply_temperature",
    "assert_disjoint_splits",
    "auc_rank",
    "average_precision",
    "cluster_bootstrap_ci",
    "eer",
    "expected_calibration_error",
    "fit_temperature",
    "summarize_second_opinion",
    "tpr_at_fpr",
]

TEMPERATURE_MIN = 0.05
TEMPERATURE_MAX = 20.0


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def _as_finite_1d(values: object, name: str) -> np.ndarray:
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric, got {type(values).__name__}") from exc
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values (no NaN/inf)")
    return arr


def _as_labels(values: object, n: int, name: str = "labels") -> np.ndarray:
    labels = _as_finite_1d(values, name)
    if labels.shape[0] != n:
        raise ValueError(
            f"{name} length {labels.shape[0]} does not match scores length {n}"
        )
    if not np.isin(labels, (0.0, 1.0)).all():
        raise ValueError(f"{name} must contain only 0 (real) and 1 (fake)")
    return labels.astype(np.int64)


def _as_probabilities(values: object, name: str = "probs") -> np.ndarray:
    probs = _as_finite_1d(values, name)
    if float(probs.min()) < 0.0 or float(probs.max()) > 1.0:
        raise ValueError(f"{name} must lie in [0, 1], got [{probs.min()}, {probs.max()}]")
    return probs


def _as_finite_scalar(value: object, name: str) -> float:
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")  # noqa: TRY004
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out}")
    return out


def _binary_counts(labels: np.ndarray) -> tuple[int, int]:
    n1 = int(labels.sum())
    return n1, int(labels.shape[0] - n1)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _roc_points(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ROC points (FPR, TPR) at every distinct score, plus (0, 0) / (1, 1)."""
    n1, n0 = _binary_counts(labels)
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    last_of_block = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), len(sorted_scores) - 1]
    tp = np.cumsum(sorted_labels)[last_of_block]
    fp = (last_of_block + 1) - tp
    tpr = tp / n1
    fpr = fp / n0
    if float(fpr[-1]) < 1.0 or float(tpr[-1]) < 1.0:
        fpr = np.r_[fpr, 1.0]
        tpr = np.r_[tpr, 1.0]
    if float(fpr[0]) > 0.0 or float(tpr[0]) > 0.0:
        fpr = np.r_[0.0, fpr]
        tpr = np.r_[0.0, tpr]
    return fpr.astype(np.float64), tpr.astype(np.float64)


# ---------------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------------
def auc_rank(scores: Sequence[float] | np.ndarray, labels: Sequence[int] | np.ndarray) -> float:
    """Tie-aware ROC AUC (Mann-Whitney); ``nan`` if a class is absent.

    Equivalent to ``sklearn.metrics.roc_auc_score`` including tie handling.
    """
    s = _as_finite_1d(scores, "scores")
    y = _as_labels(labels, len(s))
    n1, n0 = _binary_counts(y)
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(s_sorted) != 0) + 1, len(s_sorted)]
    avg_rank = (boundaries[:-1] + boundaries[1:] + 1.0) / 2.0
    ranks = np.repeat(avg_rank, np.diff(boundaries))
    pos_rank_sum = float(ranks[y_sorted == 1].sum())
    return (pos_rank_sum - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def average_precision(
    scores: Sequence[float] | np.ndarray, labels: Sequence[int] | np.ndarray
) -> float:
    """Average precision with step interpolation (same convention as sklearn).

    Thresholds are the distinct score values in descending order; each point
    contributes ``(recall_i - recall_{i-1}) * precision_i``. Returns ``nan`` if
    a class is absent.
    """
    s = _as_finite_1d(scores, "scores")
    y = _as_labels(labels, len(s))
    n1, _ = _binary_counts(y)
    if n1 == 0 or n1 == len(y):
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    last_of_block = np.r_[np.flatnonzero(np.diff(s_sorted) != 0), len(s_sorted) - 1]
    tp = np.cumsum(y_sorted)[last_of_block].astype(np.float64)
    fp = (last_of_block + 1).astype(np.float64) - tp
    precision = tp / (tp + fp)
    recall = tp / n1
    # Sum over recall steps (0 -> ... -> 1); precision is taken AFTER adding the
    # block that produced the step, matching sklearn's step interpolation.
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def tpr_at_fpr(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    fpr: float = 0.01,
) -> float:
    """TPR at a target FPR, with the threshold chosen on observed REAL scores.

    Let ``k = floor(fpr * n_real)``. The threshold is placed just above the
    ``(k + 1)``-th largest real score, i.e. at most ``k`` real scores pass
    (``k / n_real <= fpr``). In a gap between real scores the lowest such
    threshold is used, so a fake score in that gap still counts — this is the
    maximal empirical TPR subject to the FPR budget, matching the best point of
    an ROC curve scanned at every score. Tied real scores are conservative
    (the threshold moves above the whole tied block). ``k = 0`` reports the
    zero-FPR operating point (no ``nan``); ``nan`` is returned only when a
    class is absent.
    """
    s = _as_finite_1d(scores, "scores")
    y = _as_labels(labels, len(s))
    target = _as_finite_scalar(fpr, "fpr")
    if not 0.0 < target < 1.0:
        raise ValueError(f"fpr must be in (0, 1), got {target}")
    real, fake = s[y == 0], s[y == 1]
    if real.size == 0 or fake.size == 0:
        return float("nan")
    budget = math.floor(target * real.size)
    real_desc = np.sort(real)[::-1]
    if budget >= real_desc.size:
        return 1.0
    boundary = float(real_desc[budget])  # (budget+1)-th largest real score
    # Strict '>' is the threshold 'just above boundary': budget or fewer real
    # scores pass, and fakes above the boundary are detected.
    return float(np.mean(fake > boundary))


def eer(scores: Sequence[float] | np.ndarray, labels: Sequence[int] | np.ndarray) -> float:
    """Equal error rate: FPR at the ROC point where ``FPR == 1 - TPR``.

    Linear interpolation between adjacent empirical ROC points. Lower is
    better; returns ``nan`` if a class is absent.
    """
    s = _as_finite_1d(scores, "scores")
    y = _as_labels(labels, len(s))
    n1, n0 = _binary_counts(y)
    if n1 == 0 or n0 == 0:
        return float("nan")
    fpr_curve, tpr_curve = _roc_points(s, y)
    gap = fpr_curve + tpr_curve - 1.0  # FPR - FNR
    if not bool((gap >= 0.0).any()):
        return float("nan")
    i = int(np.argmax(gap >= 0.0))
    if i == 0:
        return float(fpr_curve[0])
    denom = float(gap[i] - gap[i - 1])
    frac = 0.0 if denom == 0.0 else float(-gap[i - 1] / denom)
    return float(fpr_curve[i - 1] + frac * (fpr_curve[i] - fpr_curve[i - 1]))


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
def expected_calibration_error(
    probs: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    n_bins: int = 10,
) -> float:
    """ECE with equal-width bins on [0, 1] (see module docstring).

    Bin ``b`` covers ``[b/n_bins, (b+1)/n_bins)`` with the final bin closed at
    1.0. Confidence = mean probability in bin, accuracy = mean label in bin.
    The score is the count-weighted mean absolute gap; lower is better.
    """
    p = _as_probabilities(probs, "probs")
    y = _as_labels(labels, len(p))
    if isinstance(n_bins, (bool, np.bool_)) or not isinstance(n_bins, (int, np.integer)):
        raise ValueError(f"n_bins must be a positive int, got {type(n_bins).__name__}")  # noqa: TRY004
    if int(n_bins) < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    bins = int(n_bins)
    bin_idx = np.minimum((p * bins).astype(np.int64), bins - 1)
    total = 0.0
    for b in range(bins):
        mask = bin_idx == b
        count = int(mask.sum())
        if count == 0:
            continue
        confidence = float(p[mask].mean())
        accuracy = float(y[mask].mean())
        total += (count / len(p)) * abs(accuracy - confidence)
    return float(total)


def _nll_at_log_t(z: np.ndarray, y: np.ndarray, log_t: float) -> float:
    temperature = math.exp(float(log_t))
    u = z / temperature
    return float(np.mean(np.logaddexp(0.0, u) - y * u))


def _golden_section_log_t(z: np.ndarray, y: np.ndarray, lo: float, hi: float) -> float:
    """Deterministic 1-D minimisation of NLL over log(T) on [lo, hi]."""
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - inv_phi * (b - a)
    d = a + inv_phi * (b - a)
    fc, fd = _nll_at_log_t(z, y, c), _nll_at_log_t(z, y, d)
    for _ in range(80):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - inv_phi * (b - a)
            fc = _nll_at_log_t(z, y, c)
        else:
            a, c, fc = c, d, fd
            d = a + inv_phi * (b - a)
            fd = _nll_at_log_t(z, y, d)
        if b - a < 1e-9:
            break
    return (a + b) / 2.0


def _grid_fit_log_t(z: np.ndarray, y: np.ndarray) -> float:
    lo, hi = math.log(TEMPERATURE_MIN), math.log(TEMPERATURE_MAX)
    grid = np.linspace(lo, hi, 801)
    nll = np.array([_nll_at_log_t(z, y, g) for g in grid])
    best = int(np.argmin(nll))
    left = grid[max(0, best - 1)]
    right = grid[min(len(grid) - 1, best + 1)]
    if left == right:
        return float(grid[best])
    return _golden_section_log_t(z, y, float(left), float(right))


def fit_temperature(
    logits: Sequence[float] | np.ndarray, labels: Sequence[int] | np.ndarray
) -> float:
    """Fit binary temperature ``T > 0`` for ``p = sigmoid(logit / T)``.

    Minimises mean binary NLL with a deterministic L-BFGS-B run when SciPy is
    available, else a deterministic grid + golden-section search. ``T`` is
    clipped to ``[0.05, 20]``. Degenerate inputs (one class, fewer than two
    samples, or constant logits) return ``1.0`` because temperature cannot be
    identified meaningfully there. The result is always finite and positive.
    """
    z = _as_finite_1d(logits, "logits")
    y = _as_labels(labels, len(z)).astype(np.float64)
    n1, n0 = _binary_counts(y.astype(np.int64))
    if n1 == 0 or n0 == 0 or len(z) < 2 or float(np.ptp(z)) == 0.0:
        return 1.0
    lo, hi = math.log(TEMPERATURE_MIN), math.log(TEMPERATURE_MAX)
    best_log_t: float
    try:
        from scipy.optimize import minimize  # type: ignore[import-not-found]

        result = minimize(
            lambda v: _nll_at_log_t(z, y, float(v[0])),
            x0=np.array([0.0]),
            method="L-BFGS-B",
            bounds=[(lo, hi)],
            options={"maxiter": 200, "ftol": 1e-12, "gtol": 1e-8},
        )
        if result.success and np.isfinite(result.x[0]):
            best_log_t = float(result.x[0])
        else:
            best_log_t = _grid_fit_log_t(z, y)
    except Exception:  # noqa: BLE001 - scipy absent or optimizer failure: fallback
        best_log_t = _grid_fit_log_t(z, y)
    temperature = math.exp(best_log_t)
    if not math.isfinite(temperature) or temperature <= 0.0:
        return 1.0
    return float(min(max(temperature, TEMPERATURE_MIN), TEMPERATURE_MAX))


def apply_temperature(
    logits: Sequence[float] | np.ndarray, temperature: float
) -> np.ndarray:
    """Return calibrated probabilities ``sigmoid(logit / T)``.

    ``temperature`` must be a finite positive scalar. The output has the same
    shape as ``logits`` (one-dimensional) and lies in (0, 1).
    """
    z = _as_finite_1d(logits, "logits")
    t = _as_finite_scalar(temperature, "temperature")
    if t <= 0.0:
        raise ValueError(f"temperature must be > 0, got {t}")
    return _sigmoid(z / t)


# ---------------------------------------------------------------------------
# Uncertainty, aggregation, leakage and second opinion
# ---------------------------------------------------------------------------
def cluster_bootstrap_ci(
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    clusters: Sequence[Hashable] | np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n: int = 1000,
    seed: int = 20261204,
) -> tuple[float, float]:
    """Percentile bootstrap CI (2.5 %, 97.5 %) resampling whole clusters.

    Frames from the same video/identity move together, so this is the correct
    uncertainty unit. Resamples whose metric is non-finite, raises, or contains
    only one class are skipped. Returns ``(nan, nan)`` when fewer than two
    clusters exist or every resample is degenerate.
    """
    s = _as_finite_1d(scores, "scores")
    y = _as_labels(labels, len(s))
    cluster_list = list(clusters)
    if len(cluster_list) != len(s):
        raise ValueError(
            f"clusters length {len(cluster_list)} does not match scores length {len(s)}"
        )
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or int(n) <= 0:
        raise ValueError(f"n must be a positive int, got {n!r}")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an int, got {type(seed).__name__}")  # noqa: TRY004
    if not callable(metric_fn):
        raise ValueError("metric_fn must be callable")  # noqa: TRY004
    groups: dict[Hashable, list[int]] = {}
    for idx, cluster in enumerate(cluster_list):
        if isinstance(cluster, (float, np.floating)) and not math.isfinite(float(cluster)):
            raise ValueError(f"clusters contains a non-finite id at index {idx}: {cluster!r}")
        try:
            groups.setdefault(cluster, []).append(idx)
        except TypeError as exc:
            raise ValueError(f"clusters must be hashable ids, got {cluster!r}") from exc
    keys = list(groups)
    if len(keys) < 2:
        return float("nan"), float("nan")
    members = [np.asarray(groups[k], dtype=np.int64) for k in keys]
    rng = np.random.default_rng(int(seed))
    values: list[float] = []
    for _ in range(int(n)):
        pick = rng.integers(0, len(keys), size=len(keys))
        idx = np.concatenate([members[int(i)] for i in pick])
        resampled = y[idx]
        if int(resampled.min()) == int(resampled.max()):
            continue
        try:
            value = float(metric_fn(s[idx], resampled))
        except Exception:  # noqa: BLE001, S112 - a degenerate resample must not abort the CI
            continue
        if math.isfinite(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan")
    lo, hi = np.percentile(np.asarray(values, dtype=np.float64), [2.5, 97.5])
    return float(lo), float(hi)


def aggregate_video_scores(per_frame_logits: object) -> dict[str, float | int]:
    """Aggregate one video's per-frame logits into mean, max and combined score.

    ``per_frame_logits`` is a 1-D sequence of frame logits, or a sequence of
    per-frame arrays (flattened in order). The combined score is
    ``0.5 * (mean + max)`` in logit space. Evaluate at the video/identity level:
    aggregating randomly sampled frames from the same video leaks correlation
    into confidence intervals.
    """
    if isinstance(per_frame_logits, np.ndarray):
        arr = per_frame_logits.ravel()
    else:
        items = list(per_frame_logits)  # type: ignore[arg-type]
        if not items:
            raise ValueError("per_frame_logits must not be empty")
        if any(np.ndim(item) > 0 for item in items):
            parts = [np.asarray(item, dtype=np.float64).ravel() for item in items]
            if any(part.size == 0 for part in parts):
                raise ValueError("per-frame logits must not contain empty arrays")
            arr = np.concatenate(parts)
        else:
            arr = np.asarray(items, dtype=np.float64)
    flat = _as_finite_1d(arr, "per_frame_logits")
    mean = float(flat.mean())
    maximum = float(flat.max())
    return {
        "mean": mean,
        "max": maximum,
        "combined": 0.5 * (mean + maximum),
        "n": int(flat.size),
    }


def assert_disjoint_splits(
    train_ids: Iterable[Hashable],
    val_ids: Iterable[Hashable],
    test_ids: Iterable[Hashable],
) -> None:
    """Raise ``ValueError`` if train/val/test ids (videos or identities) overlap.

    Passing train/val/test all at once keeps identity leakage checked at one
    boundary; all three pairwise intersections are reported with the offending
    ids. Empty splits are allowed and disjoint by definition.
    """
    splits = {
        "train": set(train_ids),
        "val": set(val_ids),
        "test": set(test_ids),
    }
    problems: list[str] = []
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = splits[a] & splits[b]
        if overlap:
            shown = sorted(str(v) for v in overlap)
            problems.append(f"{a}/{b} overlap ({len(overlap)}): {shown}")
    if problems:
        raise ValueError("split leakage detected — " + "; ".join(problems))


def summarize_second_opinion(
    primary: Mapping[str, float | None], secondary: Mapping[str, float | None]
) -> dict[str, Any]:
    """Compare two score maps for reporting only (no fusion/verdict changes).

    Only names present in both maps with a numeric score participate. Reports
    ``n``, agreement at a 0.5 cut, mean absolute difference, and the sorted
    names where the 0.5 decisions differ. ``None`` scores are skipped; NaN/inf
    numeric scores raise ``ValueError``.
    """
    if not isinstance(primary, Mapping) or not isinstance(secondary, Mapping):
        raise ValueError("primary and secondary must be mappings name -> score")  # noqa: TRY004
    common = set(primary) & set(secondary)
    diffs: list[float] = []
    disagreements: list[str] = []
    skipped_none = 0
    for name in sorted(common, key=str):
        a_raw, b_raw = primary[name], secondary[name]
        if a_raw is None or b_raw is None:
            skipped_none += 1
            continue
        a = _as_finite_scalar(a_raw, f"primary[{name!r}]")
        b = _as_finite_scalar(b_raw, f"secondary[{name!r}]")
        diffs.append(abs(a - b))
        if (a >= 0.5) != (b >= 0.5):
            disagreements.append(str(name))
    n = len(diffs)
    return {
        "n": n,
        "threshold": 0.5,
        "agreement": (float(1.0 - len(disagreements) / n) if n else None),
        "mean_abs_diff": (float(np.mean(diffs)) if n else None),
        "disagreements": disagreements,
        "n_skipped_none": skipped_none,
        "n_missing_primary": len(set(secondary) - set(primary)),
        "n_missing_secondary": len(set(primary) - set(secondary)),
    }
