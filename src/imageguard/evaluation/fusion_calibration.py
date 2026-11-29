"""Fusion calibration — Platt 1-D calibration + stacked logistic over member scores.

Module 2 of the fusion dev-study API contract. Pure numpy + stdlib, fully
deterministic (no randomness anywhere). Labels: True = fake, False = real.
All inputs are validated and errors are raised — TypeError for wrong argument
types, ValueError for invalid values. No silent fallback.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["apply_stacked", "fit_stacked_logistic", "platt_apply", "platt_fit"]


def _as_finite_float(value: object, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{label} must be a real number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite, got {result}")
    return result


def _as_label(value: object, label: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(
            f"{label} must be bool (True=fake, False=real), got {type(value).__name__}"
        )
    return bool(value)


def _sigmoid_scalar(z: float) -> float:
    """Numerically stable logistic sigmoid for a scalar."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _newton_logistic(
    design: np.ndarray, y: np.ndarray, reg: np.ndarray, max_iter: int, grad_tol: float
) -> np.ndarray:
    """Minimize mean logistic loss + 0.5 * beta @ reg @ beta by Newton with an
    Armijo backtracking line search. The L2 term makes the objective strictly
    convex, so the iteration converges even on separable data. Deterministic."""
    beta = np.zeros(design.shape[1], dtype=np.float64)
    n = len(y)

    def objective(value: np.ndarray) -> float:
        logits = design @ value
        return float(
            np.mean(np.logaddexp(0.0, logits) - y * logits) + 0.5 * value @ reg @ value
        )

    for _ in range(max_iter):
        logits = design @ beta
        probabilities = np.exp(-np.logaddexp(0.0, -logits))
        gradient = design.T @ ((probabilities - y) / n) + reg @ beta
        if float(np.max(np.abs(gradient))) <= grad_tol:
            return beta
        curvature = probabilities * (1.0 - probabilities) / n
        hessian = (design.T * curvature) @ design + reg
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        current = objective(beta)
        descent = float(gradient @ step)
        step_size = 1.0
        for _ in range(50):
            candidate = beta - step_size * step
            if objective(candidate) <= current - 1e-4 * step_size * descent:
                beta = candidate
                break
            step_size *= 0.5
        else:
            raise ValueError("logistic optimizer line search did not converge")
    raise ValueError(f"logistic optimizer did not converge within max_iter={max_iter}")


def platt_fit(
    scores: list[float], labels: list[bool], *, l2: float = 1e-3
) -> tuple[float, float]:
    """1-D logistic (Platt) calibration fit on scores -> P(fake). Returns (a, b)
    such that p = sigmoid(a*score + b). Pure numpy Newton iteration, deterministic.
    The l2 penalty on both parameters keeps the objective strictly convex, so the
    fit converges robustly even when the scores are perfectly separable."""
    if len(scores) != len(labels):
        raise ValueError(
            f"scores and labels must have equal length, got {len(scores)} != {len(labels)}"
        )
    if len(scores) == 0:
        raise ValueError("platt_fit needs at least one row")
    l2 = _as_finite_float(l2, "l2")
    if l2 <= 0.0:
        raise ValueError(f"l2 must be > 0 so separable data still converges, got {l2}")
    x = np.array(
        [_as_finite_float(s, f"scores[{i}]") for i, s in enumerate(scores)],
        dtype=np.float64,
    )
    y = np.array(
        [1.0 if _as_label(v, f"labels[{i}]") else 0.0 for i, v in enumerate(labels)],
        dtype=np.float64,
    )
    if not bool((y == 0.0).any()) or not bool((y == 1.0).any()):
        raise ValueError("platt_fit needs both classes present (True=fake, False=real)")
    design = np.column_stack((x, np.ones(len(x), dtype=np.float64)))
    beta = _newton_logistic(design, y, l2 * np.eye(2), max_iter=100, grad_tol=1e-10)
    return float(beta[0]), float(beta[1])


def platt_apply(
    scores: list[float | None], params: tuple[float, float]
) -> list[float | None]:
    """Apply sigmoid(a*x+b); None stays None."""
    if len(params) != 2:
        raise ValueError(f"params must be a (a, b) pair, got length {len(params)}")
    a = _as_finite_float(params[0], "params[0]")
    b = _as_finite_float(params[1], "params[1]")
    result: list[float | None] = []
    for i, score in enumerate(scores):
        if score is None:
            result.append(None)
        else:
            result.append(
                _sigmoid_scalar(a * _as_finite_float(score, f"scores[{i}]") + b)
            )
    return result


def fit_stacked_logistic(
    features: list[list[float | None]],
    labels: list[bool],
    *,
    l2: float = 1.0,
    max_iter: int = 200,
) -> dict:
    """Logistic regression over member-score features. Rows with any None feature
    are DROPPED from the fit (report count). Pure numpy Newton/line-search,
    standardized inside fit; returns {"weights","bias","mean","std","n_fit","n_dropped"}
    JSON-able. Raise ValueError if fewer than 2 complete rows per class."""
    if len(features) != len(labels):
        raise ValueError(
            f"features and labels must have equal length, got {len(features)} != {len(labels)}"
        )
    if len(features) == 0:
        raise ValueError("fit_stacked_logistic needs at least one row")
    l2 = _as_finite_float(l2, "l2")
    if l2 <= 0.0:
        raise ValueError(f"l2 must be > 0, got {l2}")
    if isinstance(max_iter, (bool, np.bool_)) or not isinstance(
        max_iter, (int, np.integer)
    ):
        raise TypeError(
            f"max_iter must be a positive int, got {type(max_iter).__name__}"
        )
    max_iter = int(max_iter)
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")

    parsed: list[list[float | None]] = []
    width: int | None = None
    for i, row in enumerate(features):
        if not isinstance(row, (list, tuple, np.ndarray)):
            raise TypeError(
                f"features[{i}] must be a sequence, got {type(row).__name__}"
            )
        if width is None:
            width = len(row)
            if width == 0:
                raise ValueError("feature rows must be non-empty")
        elif len(row) != width:
            raise ValueError(f"features[{i}] has length {len(row)}, expected {width}")
        parsed.append(
            [
                None if cell is None else _as_finite_float(cell, f"features[{i}][{j}]")
                for j, cell in enumerate(row)
            ]
        )
    y_all = [_as_label(v, f"labels[{i}]") for i, v in enumerate(labels)]

    keep = [i for i, row in enumerate(parsed) if all(cell is not None for cell in row)]
    n_dropped = len(parsed) - len(keep)
    if not keep:
        raise ValueError("no complete rows: every row has at least one None feature")
    x = np.array([parsed[i] for i in keep], dtype=np.float64)
    y = np.array([1.0 if y_all[i] else 0.0 for i in keep], dtype=np.float64)
    counts = np.bincount(y.astype(np.int64), minlength=2)
    if int(counts[0]) < 2 or int(counts[1]) < 2:
        raise ValueError(
            "fewer than 2 complete rows per class: need >= 2 real and >= 2 fake "
            f"complete rows, got real={int(counts[0])}, fake={int(counts[1])}"
        )

    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-12] = 1.0
    z = (x - mean) / std
    design = np.column_stack((z, np.ones(len(z), dtype=np.float64)))
    reg = np.diag([l2] * x.shape[1] + [0.0])
    beta = _newton_logistic(design, y, reg, max_iter=max_iter, grad_tol=1e-10)

    return {
        "weights": [float(v) for v in beta[:-1]],
        "bias": float(beta[-1]),
        "mean": [float(v) for v in mean],
        "std": [float(v) for v in std],
        "n_fit": len(y),
        "n_dropped": int(n_dropped),
    }


def apply_stacked(
    model: dict, features: list[list[float | None]]
) -> list[float | None]:
    """P(fake) per row; None if any feature is None."""
    if not isinstance(model, dict):
        raise TypeError(f"model must be a dict, got {type(model).__name__}")
    for key in ("weights", "bias", "mean", "std"):
        if key not in model:
            raise ValueError(f"model is missing required key '{key}'")
    raw_weights = model["weights"]
    raw_mean = model["mean"]
    raw_std = model["std"]
    for key, raw in (("weights", raw_weights), ("mean", raw_mean), ("std", raw_std)):
        if not isinstance(raw, (list, tuple, np.ndarray)):
            raise TypeError(
                f"model['{key}'] must be a sequence, got {type(raw).__name__}"
            )
    weights = [
        _as_finite_float(v, f"model['weights'][{i}]") for i, v in enumerate(raw_weights)
    ]
    bias = _as_finite_float(model["bias"], "model['bias']")
    mean = [_as_finite_float(v, f"model['mean'][{i}]") for i, v in enumerate(raw_mean)]
    std = [_as_finite_float(v, f"model['std'][{i}]") for i, v in enumerate(raw_std)]
    if not weights:
        raise ValueError("model['weights'] must be non-empty")
    if not (len(weights) == len(mean) == len(std)):
        raise ValueError(
            "model length mismatch: weights/mean/std must have equal length, got "
            f"{len(weights)}/{len(mean)}/{len(std)}"
        )
    if any(s <= 0.0 for s in std):
        raise ValueError("model['std'] entries must all be > 0")

    result: list[float | None] = []
    for i, row in enumerate(features):
        if not isinstance(row, (list, tuple, np.ndarray)):
            raise TypeError(
                f"features[{i}] must be a sequence, got {type(row).__name__}"
            )
        if len(row) != len(weights):
            raise ValueError(
                f"features[{i}] has length {len(row)}, expected {len(weights)}"
            )
        if any(cell is None for cell in row):
            result.append(None)
            continue
        values = [
            _as_finite_float(cell, f"features[{i}][{j}]") for j, cell in enumerate(row)
        ]
        z = bias
        for w, v, m, s in zip(weights, values, mean, std):
            z += w * (v - m) / s
        result.append(_sigmoid_scalar(z))
    return result
