"""Deterministic grouped development evaluation and NumPy logistic fitting.

Only independently labelled ``dev`` rows enter this module. Standardization is
fit afresh inside each training fold; no test data or test threshold is used.
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from imageguard.forensics.auxiliary.deepfake_model import (
    EXTRACTOR_VARIANT,
    FEATURE_NAMES,
    FEATURE_SCHEMA,
    LOG1P_FEATURES,
    MAX_MODEL_BYTES,
    MAX_TRAINING_SAMPLES,
    MODEL_FORMAT,
    MODEL_FORMAT_V2,
    SCORE_DEFINITION,
    V2_TRANSFORM,
    _feature_vector,
    _hash,
    _number,
    apply_v2_transform,
    config_digest,
    validate_model,
    validate_training_sample,
)


def _solve_newton_logistic(z: np.ndarray, y: np.ndarray, l2: float) -> tuple[np.ndarray, float, int]:
    """Minimize class-balanced mean logistic loss + l2/2 * ||w||^2."""
    design = np.column_stack((z, np.ones(len(z))))
    counts = np.bincount(y, minlength=2)
    if np.any(counts == 0):
        raise ValueError("each training fold must contain both real and fake labels")
    sample_weight = 1.0 / (2.0 * counts[y])
    regularization = np.diag([l2] * z.shape[1] + [0.0])
    beta = np.zeros(design.shape[1], dtype=np.float64)

    def objective(value: np.ndarray) -> float:
        logits = design @ value
        return float(sample_weight @ (np.logaddexp(0.0, logits) - y * logits)
                     + 0.5 * value @ regularization @ value)

    for iteration in range(101):
        logits = design @ beta
        probabilities = np.exp(-np.logaddexp(0.0, -logits))
        gradient = design.T @ (sample_weight * (probabilities - y)) + regularization @ beta
        if np.max(np.abs(gradient)) <= 1e-8:
            return beta[:-1], float(beta[-1]), iteration
        if iteration == 100:
            break
        curvature = sample_weight * probabilities * (1.0 - probabilities)
        hessian = (design.T * curvature) @ design + regularization
        step = np.linalg.solve(hessian, gradient)
        current = objective(beta)
        step_size = 1.0
        descent = float(gradient @ step)
        for _ in range(30):
            candidate = beta - step_size * step
            if objective(candidate) <= current - 1e-4 * step_size * descent:
                beta = candidate
                break
            step_size *= 0.5
        else:
            raise ValueError("logistic optimizer line search did not converge")
    raise ValueError("logistic optimizer did not converge within 100 iterations")


def _fit_logistic(x: np.ndarray, y: np.ndarray, l2: float) -> dict:
    """Fit v1 standard-scaled logistic classifier on raw features."""
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    z = (x - mean) / scale
    weights, intercept, iterations = _solve_newton_logistic(z, y, l2)
    return {"mean": mean, "scale": scale, "weights": weights,
            "intercept": intercept, "iterations": iterations}


def _fit_logistic_v2(x: np.ndarray, y: np.ndarray, l2: float) -> dict:
    """Fit v2 log1p + fold-winsorized + IQR-scaled logistic classifier."""
    x_t = apply_v2_transform(x)
    clip_low = np.percentile(x_t, 1.0, axis=0)
    clip_high = np.maximum(np.percentile(x_t, 99.0, axis=0), clip_low)
    x_c = np.clip(x_t, clip_low, clip_high)
    center = np.median(x_c, axis=0)
    q75, q25 = np.percentile(x_c, [75.0, 25.0], axis=0)
    scale = (q75 - q25) / 1.3489795003921634
    std = x_c.std(axis=0)
    scale = np.where(scale < 1e-9, std, scale)
    scale[scale < 1e-12] = 1.0
    z = (x_c - center) / scale
    weights, intercept, iterations = _solve_newton_logistic(z, y, l2)
    return {
        "clip_low": clip_low, "clip_high": clip_high,
        "mean": center, "scale": scale, "weights": weights,
        "intercept": intercept, "iterations": iterations,
    }


def _score_fit(x: np.ndarray, fit: dict, model_version: str) -> np.ndarray:
    if model_version == "v2":
        x_t = apply_v2_transform(x, fit["clip_low"], fit["clip_high"])
    else:
        x_t = x
    return ((x_t - fit["mean"]) / fit["scale"]) @ fit["weights"] + fit["intercept"]


def _calibrate_fpr_threshold(scores: np.ndarray, labels: np.ndarray, fpr_cap: float) -> float:
    """Choose the lowest margin threshold on training OOF where real FPR <= fpr_cap."""
    valid = np.isfinite(scores)
    if not np.any(valid):
        return 0.0
    s_valid = scores[valid]
    y_valid = labels[valid]
    real_scores = s_valid[y_valid == 0]
    fake_scores = s_valid[y_valid == 1]
    n_real = len(real_scores)
    n_fake = len(fake_scores)
    if n_real == 0 or n_fake == 0:
        return 0.0
    best_t = float(np.max(real_scores)) + 1e-6
    best_tpr = -1.0
    for cand in sorted({float(s) for s in s_valid}, reverse=True):
        fpr = float(np.sum(real_scores >= cand) / n_real)
        if fpr <= fpr_cap:
            tpr = float(np.sum(fake_scores >= cand) / n_fake)
            if tpr >= best_tpr:
                best_tpr = tpr
                best_t = cand
    return best_t


def _inner_oof_select(
    rows: list[dict], x: np.ndarray, y: np.ndarray, *,
    l2: float, l2_grid: tuple[float, ...] | None, fpr_cap: float, seed: int,
    model_version: str,
) -> tuple[float, float]:
    """Select L2 (if grid given) and FPR-capped threshold using inner grouped OOF only."""
    class_groups = [{row["source_group"] for row in rows if row["label"] == label} for label in ("real", "fake")]
    inner_folds_n = min(3, *(len(g) for g in class_groups))
    if inner_folds_n < 2:
        fit = _fit_logistic_v2(x, y, l2) if model_version == "v2" else _fit_logistic(x, y, l2)
        scores = _score_fit(x, fit, model_version)
        return l2, _calibrate_fpr_threshold(scores, y, fpr_cap)

    inner_folds = _grouped_folds(rows, y, inner_folds_n, seed)
    candidates = tuple(sorted(set(l2_grid), reverse=True)) if l2_grid else (l2,)
    best_l2 = candidates[0]
    best_auc = -1.0
    best_oof = np.zeros(len(y), dtype=np.float64)
    for cand_l2 in candidates:
        oof = np.full(len(y), np.nan)
        for val_idx in inner_folds:
            tr = np.ones(len(y), dtype=bool)
            tr[val_idx] = False
            fit = _fit_logistic_v2(x[tr], y[tr], cand_l2) if model_version == "v2" else _fit_logistic(x[tr], y[tr], cand_l2)
            oof[val_idx] = _score_fit(x[val_idx], fit, model_version)
        auc = _auc(oof, y)
        if auc > best_auc + 1e-12:
            best_auc = auc
            best_l2 = cand_l2
            best_oof = oof
    threshold = _calibrate_fpr_threshold(best_oof, y, fpr_cap)
    return best_l2, threshold


def _grouped_folds(rows: list[dict], labels: np.ndarray, folds: int, seed: int) -> list[list[int]]:
    """Create deterministic group-disjoint folds containing both classes.

    Seed ties, distribute mixed groups first, then fill missing classes using
    single-class groups. This guarantees class coverage whenever each class
    occurs in at least ``folds`` groups, including unbalanced group sizes.
    """
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[row["source_group"]].append(index)
    counts = {group: np.bincount(labels[indices], minlength=2) for group, indices in grouped.items()}
    rng = np.random.default_rng(seed)
    names = sorted(grouped)
    rng.shuffle(names)
    names.sort(key=lambda group: -len(grouped[group]))
    mixed = [group for group in names if np.all(counts[group] > 0)]
    pure = {label: [group for group in names if counts[group][1 - label] == 0] for label in (0, 1)}
    assignments: list[list[int]] = [[] for _ in range(folds)]
    fold_counts = np.zeros((folds, 2), dtype=np.int64)

    def assign(group: str, fold: int) -> None:
        assignments[fold].extend(grouped[group])
        fold_counts[fold] += counts[group]

    used: set[str] = set()
    for fold, group in enumerate(mixed[:folds]):
        assign(group, fold)
        used.add(group)
    for label in (0, 1):
        candidates = iter(pure[label])
        for fold in range(folds):
            if fold_counts[fold, label] == 0:
                group = next(candidates)
                assign(group, fold)
                used.add(group)
    totals = np.bincount(labels, minlength=2).astype(float)
    for group in names:
        if group in used:
            continue
        # Keep class fractions near their ideal share, using only dev labels.
        costs = []
        for fold in range(folds):
            candidate = fold_counts.copy()
            candidate[fold] += counts[group]
            costs.append(float(np.sum((candidate / totals - 1.0 / folds) ** 2)))
        fold = min(range(folds), key=lambda index: (costs[index], len(assignments[index]), index))
        assign(group, fold)
    return [sorted(indices) for indices in assignments]


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    # Every validation fold and the complete OOF set have both classes.
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and scores[order[end]] == scores[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    n_fake = int(labels.sum())
    n_real = len(labels) - n_fake
    return float((ranks[labels == 1].sum() - n_fake * (n_fake + 1) / 2) / (n_fake * n_real))


def _metrics(scores: np.ndarray, labels: np.ndarray) -> dict:
    predicted_fake = scores >= 0.0
    fake = labels == 1
    recall = float(np.mean(predicted_fake[fake]))
    fpr = float(np.mean(predicted_fake[~fake]))
    return {
        "n": len(labels), "n_real": int((~fake).sum()), "n_fake": int(fake.sum()),
        "roc_auc": _auc(scores, labels), "fake_recall_at_zero": recall,
        "real_false_positive_rate_at_zero": fpr,
        "balanced_accuracy_at_zero": (recall + 1.0 - fpr) / 2.0,
    }


def fit_model(
    records: list[dict], *, config_sha256: str, manifest_sha256: str,
    l2: float = 1.0, folds: int = 5, seed: int = 20261127,
    excluded_dev: list[dict] | None = None,
    model_version: str = "v1",
    l2_grid: tuple[float, ...] | None = None,
    fpr_cap: float | None = None,
) -> tuple[dict, dict]:
    """Fit on dev only, returning a strict JSON model and honest grouped OOF report.

    Every record contains id/source_group/split/label/sha256/features. Optional
    excluded_dev rows retain source/hash provenance but never enter fitting.
    ``model_version="v1"`` keeps fixed L2 and decision threshold zero;
    ``model_version="v2"`` adds log1p/winsor/IQR scaling and inner-OOF FPR-cap
    threshold calibration strictly inside each training split.
    """
    if model_version not in ("v1", "v2"):
        raise ValueError("model_version must be 'v1' or 'v2'")
    _hash(config_sha256, "config_sha256")
    _hash(manifest_sha256, "manifest_sha256")
    l2 = _number(l2, "l2", 1e-8, 1e6)
    if l2_grid is not None:
        l2_grid = tuple(_number(v, "l2_grid", 1e-8, 1e6) for v in l2_grid)
        if not l2_grid:
            raise ValueError("l2_grid must not be empty")
    eff_fpr_cap = 0.08 if (model_version == "v2" and fpr_cap is None) else fpr_cap
    if eff_fpr_cap is not None:
        eff_fpr_cap = _number(eff_fpr_cap, "fpr_cap", 0.0, 1.0)
    if type(folds) is not int or not 2 <= folds <= 20:
        raise ValueError("folds must be an integer from 2 to 20")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an unsigned 32-bit integer")
    if not isinstance(records, list) or not records or (excluded_dev is not None and not isinstance(excluded_dev, list)):
        raise ValueError("records and excluded_dev must be lists")
    if len(records) + len(excluded_dev or []) > MAX_TRAINING_SAMPLES:
        raise ValueError("too many training provenance records")
    fitted = []
    for record in records:
        metadata = validate_training_sample(record, included=True)
        vector = _feature_vector(record.get("features"))
        fitted.append({**metadata, "features": dict(zip(FEATURE_NAMES, map(float, vector), strict=True))})
    fitted.sort(key=lambda row: row["id"])
    ledger = [{key: value for key, value in row.items() if key != "features"} for row in fitted]
    ledger.extend(validate_training_sample(row, included=False) for row in (excluded_dev or []))
    ledger.sort(key=lambda row: row["id"])
    sample_ids = [row["id"] for row in ledger]
    hashes = [row["sha256"] for row in ledger if row["sha256"] is not None]
    if len(set(sample_ids)) != len(sample_ids) or len(set(hashes)) != len(hashes):
        raise ValueError("duplicate sample id or image hash in dev provenance")
    x = np.array([_feature_vector(row["features"]) for row in fitted])
    y = np.array([int(row["label"] == "fake") for row in fitted], dtype=np.int64)
    class_groups = [{row["source_group"] for row in fitted if row["label"] == label} for label in ("real", "fake")]
    actual_folds = min(folds, *(len(groups) for groups in class_groups))
    if actual_folds < 2:
        raise ValueError("grouped validation requires at least two independent source groups per class")
    validation_folds = _grouped_folds(fitted, y, actual_folds, seed)
    oof = np.full(len(fitted), np.nan)
    fold_indices = np.full(len(fitted), -1, dtype=int)
    reports = []
    for fold_id, validation in enumerate(validation_folds):
        train = np.ones(len(fitted), dtype=bool)
        train[validation] = False
        if model_version == "v2":
            train_rows = [row for idx, row in enumerate(fitted) if train[idx]]
            fold_l2, fold_thresh = _inner_oof_select(
                train_rows, x[train], y[train],
                l2=l2, l2_grid=l2_grid, fpr_cap=float(eff_fpr_cap),
                seed=seed + fold_id + 1, model_version="v2",
            )
            fit = _fit_logistic_v2(x[train], y[train], fold_l2)
            scores = _score_fit(x[validation], fit, "v2") - fold_thresh
        else:
            fold_l2, fold_thresh = l2, 0.0
            fit = _fit_logistic(x[train], y[train], fold_l2)
            scores = _score_fit(x[validation], fit, "v1")
        oof[validation] = scores
        fold_indices[validation] = fold_id
        reports.append({
            "fold": fold_id, "n_train": int(train.sum()),
            "l2": fold_l2, "decision_threshold": fold_thresh,
            "train_groups": sorted({row["source_group"] for index, row in enumerate(fitted) if train[index]}),
            "validation_groups": sorted({fitted[index]["source_group"] for index in validation}),
            "metrics": _metrics(scores, y[validation]),
        })

    if model_version == "v2":
        final_l2, final_thresh = _inner_oof_select(
            fitted, x, y, l2=l2, l2_grid=l2_grid,
            fpr_cap=float(eff_fpr_cap), seed=seed, model_version="v2",
        )
        final_fit = _fit_logistic_v2(x, y, final_l2)
        normalization = {
            "transform": V2_TRANSFORM,
            "log1p_features": list(LOG1P_FEATURES),
            "clip_low": final_fit["clip_low"].tolist(),
            "clip_high": final_fit["clip_high"].tolist(),
            "mean": final_fit["mean"].tolist(),
            "scale": final_fit["scale"].tolist(),
        }
        model = {
            "format": MODEL_FORMAT_V2, "feature_schema": FEATURE_SCHEMA, "feature_names": list(FEATURE_NAMES),
            "extractor_variant": EXTRACTOR_VARIANT, "config_sha256": config_sha256,
            "label_mapping": {"real": 0, "fake": 1}, "score_definition": SCORE_DEFINITION,
            "normalization": normalization,
            "weights": final_fit["weights"].tolist(), "intercept": final_fit["intercept"],
            "decision_threshold": float(final_thresh),
            "training": {
                "algorithm": "numpy-newton-logistic-v2",
                "objective": "class-balanced mean logistic loss + l2/2 * squared weight norm",
                "l2": final_l2, "seed": seed, "folds": actual_folds, "manifest_sha256": manifest_sha256,
                "feature_records_sha256": config_digest({"records": fitted, "excluded": [row for row in ledger if not row["included"]]}),
                "samples": ledger, "source_groups": sorted({row["source_group"] for row in ledger}),
                "image_hashes": sorted(hashes), "sample_ids": sorted(sample_ids),
                "n_fitted": len(fitted), "n_excluded": len(ledger) - len(fitted),
                "iterations": final_fit["iterations"], "converged": True,
            },
        }
    else:
        final_l2, final_thresh = l2, 0.0
        final_fit = _fit_logistic(x, y, final_l2)
        model = {
            "format": MODEL_FORMAT, "feature_schema": FEATURE_SCHEMA, "feature_names": list(FEATURE_NAMES),
            "extractor_variant": EXTRACTOR_VARIANT, "config_sha256": config_sha256,
            "label_mapping": {"real": 0, "fake": 1}, "score_definition": SCORE_DEFINITION,
            "normalization": {"mean": final_fit["mean"].tolist(), "scale": final_fit["scale"].tolist()},
            "weights": final_fit["weights"].tolist(), "intercept": final_fit["intercept"],
            "training": {
                "algorithm": "numpy-newton-logistic-v1",
                "objective": "class-balanced mean logistic loss + l2/2 * squared weight norm",
                "l2": final_l2, "seed": seed, "folds": actual_folds, "manifest_sha256": manifest_sha256,
                "feature_records_sha256": config_digest({"records": fitted, "excluded": [row for row in ledger if not row["included"]]}),
                "samples": ledger, "source_groups": sorted({row["source_group"] for row in ledger}),
                "image_hashes": sorted(hashes), "sample_ids": sorted(sample_ids),
                "n_fitted": len(fitted), "n_excluded": len(ledger) - len(fitted),
                "iterations": final_fit["iterations"], "converged": True,
            },
        }
    model["model_sha256"] = config_digest(model)
    validate_model(model, config_sha256)
    # Match save_model's exact pretty-JSON encoding, including its newline, so
    # training cannot return an artifact that the bounded loader must reject.
    if len(json.dumps(model, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8")) + 1 > MAX_MODEL_BYTES:
        raise ValueError("trained model provenance exceeds the JSON size limit")
    report = {
        "protocol": f"grouped-dev-logistic-{model_version}",
        "scope": "development cross-validation only; not a held-out test result",
        "score_definition": SCORE_DEFINITION, "config_sha256": config_sha256,
        "model_sha256": model["model_sha256"], "seed": seed,
        "requested_folds": folds, "actual_folds": actual_folds,
        "l2": final_l2,
        "hyperparameter_selection": "inner_grouped_cv_auc" if (model_version == "v2" and l2_grid) else "fixed",
        "decision_threshold": float(final_thresh),
        "threshold_selection": f"inner_oof_fpr_cap:{eff_fpr_cap}" if model_version == "v2" else "none",
        "n_fitted": len(fitted), "n_excluded": len(ledger) - len(fitted),
        "folds": reports, "out_of_fold_metrics": _metrics(oof, y),
        "out_of_fold": [{"id": row["id"], "source_group": row["source_group"], "label": row["label"],
                         "fold": int(fold_indices[index]), "decision_score": float(oof[index])}
                        for index, row in enumerate(fitted)],
    }
    return model, report
