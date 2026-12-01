"""Fusion dev study — replay and compare fusion candidates on labelled rows.

The deepfake-ensemble study already produced per-frame member scores and
verdicts; this module replays alternative fusion candidates over those rows
without re-running any detector. Candidate arithmetic mirrors the production
``deepfake_ensemble`` — weighted mean over available members with positive
weight, ``fake_thresh``/``real_thresh`` gray zone, ML-member promotion,
insufficient members below ``min_members`` — so a dev winner can graduate to
production unchanged.

Pure numpy + stdlib only; no detector, config or I/O access. Every source of
randomness is threaded through an explicit ``seed``. Labels are ``True`` for
fake and ``False`` for real; verdict strings are lowercase.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import NamedTuple

import numpy as np

STUDY_PROTOCOL = "deepfake-ensemble-study-v2"
MEMBER_KEYS: tuple[str, ...] = ("deepfake_cues", "deepfake_ml", "deepfake_screen")
# A v2 report produced with a learned DIP model renames the cues member.
LEARNED_CUES_KEY = "learned_dip"
# The production promotion rule listens only to the ML members.
ML_MEMBER_KEYS: tuple[str, ...] = ("deepfake_ml", "deepfake_screen")
DECISIONS: tuple[str, ...] = ("flagged", "not_flagged", "abstained", "unavailable")
DECIDED = frozenset({"flagged", "not_flagged"})
SUSPICIOUS_INDICATION = "suspicious_indication"


def _as_number(value: object, what: str) -> float:
    """Finite real number or ValueError; bools and non-numeric types rejected."""
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{what} must be a real number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite, got {number}")
    return number


def _as_int(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{what} must be an integer, got {type(value).__name__}")
    return int(value)


def _as_bool(value: object, what: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{what} must be a bool, got {type(value).__name__}")
    return bool(value)


def _is_fake_label(label: object, what: str) -> bool:
    """True for fake; accepts 'fake'/'real' strings and bools."""
    if isinstance(label, (bool, np.bool_)):
        return bool(label)
    if label == "fake":
        return True
    if label == "real":
        return False
    raise ValueError(f"{what} must be 'real' or 'fake' (or a bool), got {label!r}")


def _validate_labels(labels: list[bool], what: str) -> None:
    if not isinstance(labels, list):
        raise TypeError(f"{what} must be a list")
    for index, label in enumerate(labels):
        if not isinstance(label, (bool, np.bool_)):
            raise TypeError(
                f"{what}[{index}] must be a bool, got {type(label).__name__}"
            )


def _validate_decisions(decisions: list[str], what: str) -> None:
    if not isinstance(decisions, list):
        raise TypeError(f"{what} must be a list")
    for index, decision in enumerate(decisions):
        if decision not in DECISIONS:
            raise ValueError(
                f"{what}[{index}] must be one of {list(DECISIONS)}, got {decision!r}"
            )


def _validate_fpr_cap(fpr_cap: float) -> float:
    cap = _as_number(fpr_cap, "fpr_cap")
    if not 0.0 <= cap <= 1.0:
        raise ValueError(f"fpr_cap must be within [0, 1], got {cap}")
    return cap


def _check_group_label(group: object, what: str) -> None:
    if group is None:
        raise ValueError(f"{what} must not be None")
    try:
        hash(group)
    except TypeError as error:
        raise ValueError(f"{what} must be a hashable group label") from error


def load_member_rows(study: dict) -> list[dict]:
    """Extract per-frame rows from a deepfake-ensemble-study-v2 report dict.

    Returns one row per sample in report order:
    ``{"id", "label", "source_group", "scores": {member: float | None},
    "verdicts": {member: str | None}}`` for members ``deepfake_cues``,
    ``deepfake_ml`` and ``deepfake_screen``. Rows excluded at input level keep
    their ``None`` scores/verdicts and stay in the list. A report produced
    with a learned DIP model names the cues member ``learned_dip``; that entry
    is read into the ``deepfake_cues`` slot. ``label`` keeps the report value
    (``"real"``/``"fake"``). Raises ``ValueError`` when the protocol is wrong
    or a required field is missing or malformed.
    """
    if not isinstance(study, dict):
        raise TypeError("study must be a dict")
    protocol = study.get("protocol")
    if protocol != STUDY_PROTOCOL:
        raise ValueError(f"study protocol must be {STUDY_PROTOCOL!r}, got {protocol!r}")
    samples = study.get("samples")
    if not isinstance(samples, list):
        # Missing/malformed report fields are a ValueError contract (see docstring).
        raise ValueError("study.samples must be a list")  # noqa: TRY004
    return [_member_row(sample, position) for position, sample in enumerate(samples)]


def _member_row(sample: object, position: int) -> dict:
    if not isinstance(sample, dict):
        raise ValueError(f"samples[{position}] must be a dict")  # noqa: TRY004
    for key in ("id", "label", "source_group"):
        if key not in sample:
            raise ValueError(f"samples[{position}] is missing {key!r}")
    _is_fake_label(sample["label"], f"samples[{position}].label")
    detectors = sample.get("detectors")
    if not isinstance(detectors, dict):
        raise ValueError(f"samples[{position}].detectors must be a dict")  # noqa: TRY004
    scores: dict[str, float | None] = {}
    verdicts: dict[str, str | None] = {}
    for member in MEMBER_KEYS:
        entry = detectors.get(member)
        if entry is None and member == "deepfake_cues":
            entry = detectors.get(LEARNED_CUES_KEY)
        if not isinstance(entry, dict):
            raise ValueError(  # noqa: TRY004
                f"samples[{position}].detectors[{member!r}] must be an entry dict "
                f"({LEARNED_CUES_KEY!r} is accepted for the cues member)"
            )
        score = entry.get("score")
        scores[member] = (
            None
            if score is None
            else _as_number(score, f"samples[{position}].detectors[{member!r}].score")
        )
        verdict = entry.get("verdict")
        if verdict is not None and not isinstance(verdict, str):
            raise ValueError(
                f"samples[{position}].detectors[{member!r}].verdict must be a str or None"
            )
        verdicts[member] = verdict
    return {
        "id": sample["id"],
        "label": _is_fake_label(sample["label"], f"samples[{position}].label"),
        "source_group": sample["source_group"],
        "scores": scores,
        "verdicts": verdicts,
    }


def group_kfold_indices(
    groups: list[str], n_folds: int, seed: int
) -> list[tuple[list[int], list[int]]]:
    """Deterministic GroupKFold over integer row indices given per-row group labels.

    Returns ``n_folds`` ``(train_idx, val_idx)`` pairs; the validation sides
    partition all row indices and no group appears on both sides of a fold.
    Group order is shuffled with ``random.Random(seed)`` and each group is then
    assigned greedily to the lightest fold, so fold sizes stay balanced as far
    as group granularity allows (this function receives no labels, so the
    balancing is over row counts). Indices within each side are ascending.
    """
    if not isinstance(groups, list):
        raise TypeError("groups must be a list")
    if not groups:
        raise ValueError("groups must not be empty")
    order: list[object] = []
    members: dict[object, list[int]] = {}
    for index, group in enumerate(groups):
        _check_group_label(group, f"groups[{index}]")
        if group not in members:
            members[group] = []
            order.append(group)
        members[group].append(index)
    folds = _as_int(n_folds, "n_folds")
    if folds < 2:
        raise ValueError(f"n_folds must be at least 2, got {folds}")
    if folds > len(order):
        raise ValueError(
            f"n_folds ({folds}) exceeds the number of groups ({len(order)})"
        )
    seed_value = _as_int(seed, "seed")
    shuffled = list(order)
    random.Random(seed_value).shuffle(shuffled)
    fold_groups: list[list[object]] = [[] for _ in range(folds)]
    fold_rows = [0] * folds
    for group in shuffled:
        target = min(range(folds), key=lambda fold: (fold_rows[fold], fold))
        fold_groups[target].append(group)
        fold_rows[target] += len(members[group])
    splits: list[tuple[list[int], list[int]]] = []
    for assigned in fold_groups:
        val = set(assigned)
        val_idx = [index for index, group in enumerate(groups) if group in val]
        train_idx = [index for index, group in enumerate(groups) if group not in val]
        splits.append((train_idx, val_idx))
    return splits


def weighted_mean_fusion(
    scores: dict[str, float | None], weights: dict[str, float], *, min_members: int
) -> float | None:
    """Weighted mean over available members with weight>0; None if fewer than
    min_members available.

    This is the existing production arithmetic: members whose score is ``None``
    or whose weight is missing or non-positive are disabled — excluded from
    both the numerator and the denominator — and the mean is normalized by the
    total weight actually used.
    """
    if not isinstance(scores, dict):
        raise TypeError("scores must be a dict")
    if not isinstance(weights, dict):
        raise TypeError("weights must be a dict")
    minimum = _as_int(min_members, "min_members")
    if minimum < 0:
        raise ValueError(f"min_members must not be negative, got {minimum}")
    used = _usable_members(scores, weights)
    if len(used) < minimum:
        return None
    total_weight = sum(weight for _key, _score, weight in used)
    if total_weight <= 0.0:
        return None
    return sum(score * weight for _key, score, weight in used) / total_weight


def _usable_members(
    scores: dict[str, float | None], weights: dict[str, float]
) -> list[tuple[str, float, float]]:
    """(member, score, weight) for available members with positive weight."""
    usable: list[tuple[str, float, float]] = []
    for key, score in scores.items():
        if score is None:
            continue
        value = _as_number(score, f"scores[{key!r}]")
        weight = _as_number(weights.get(key, 0.0), f"weights[{key!r}]")
        if weight <= 0.0:
            continue
        usable.append((key, value, weight))
    return usable


class CandidateSpec(NamedTuple):
    """Validated replay spec (see :func:`replay_candidate`)."""

    name: str
    members: list[str]
    weights: dict[str, float]
    min_members: int
    fake_thresh: float
    real_thresh: float
    promotion: bool
    override: dict[object, dict[str, float | None]] | None


def replay_candidate(rows: list[dict], spec: dict) -> list[str]:
    """Replay one fusion candidate over rows. spec keys:

    - ``name``: candidate name (used in error messages).
    - ``members``: tuple of member keys to include (subset of
      ``deepfake_cues``/``deepfake_ml``/``deepfake_screen``).
    - ``weights``: dict member -> weight; members missing from ``weights`` are
      disabled, exactly like a zero production weight.
    - ``min_members``: minimum number of available members for a decision.
    - ``fake_thresh``: fused mean >= fake_thresh flags.
    - ``real_thresh``: fused mean <= real_thresh clears.
    - ``promotion``: when True (default False), any included ML member
      (``deepfake_ml``/``deepfake_screen``) that is available and whose verdict
      is ``suspicious_indication`` promotes the row to ``flagged`` even when
      the mean is low — the production rule, which requires
      members_available >= min_members.
    - ``member_score_override``: optional dict row-id -> member-key ->
      calibrated score replacing the reported score (used for
      calibrated/stacked variants; may be empty/None for C1-C3). Overrides for
      members not included in ``members`` are ignored.

    Rows follow the :func:`load_member_rows` shape (``id``, ``scores``,
    ``verdicts`` required here). Returns one decision per row, in row order:
    ``flagged`` when the fused mean clears ``fake_thresh`` or promotion fires,
    ``not_flagged`` when it is at most ``real_thresh``, ``abstained`` in the
    gray zone, and ``unavailable`` when no included member is available or
    fewer than ``min_members`` members are available.
    """
    decisions, _ranking = _replay(rows, spec)
    return decisions


def _replay(rows: list[dict], spec: dict) -> tuple[list[str], list[float | None]]:
    """Replay decisions plus per-row fused ranking scores (None below min_members)."""
    candidate = _validate_spec(spec)
    if not isinstance(rows, list):
        raise TypeError("rows must be a list")
    seen_ids: set[object] = set()
    for position, row in enumerate(rows):
        if not isinstance(row, dict):
            raise TypeError(f"rows[{position}] must be a dict")
        if "id" not in row:
            raise ValueError(f"rows[{position}] is missing 'id'")
        row_id = row["id"]
        try:
            hash(row_id)
        except TypeError as error:
            raise ValueError(f"rows[{position}].id must be hashable") from error
        if row_id in seen_ids:
            raise ValueError(f"rows[{position}].id {row_id!r} is duplicated")
        seen_ids.add(row_id)
    if candidate.override:
        for row_id in candidate.override:
            if row_id not in seen_ids:
                raise ValueError(
                    f"spec {candidate.name!r}: member_score_override references "
                    f"unknown row id {row_id!r}"
                )
    decisions: list[str] = []
    ranking: list[float | None] = []
    for position, row in enumerate(rows):
        scores, verdicts = _row_member_maps(row, position)
        effective: dict[str, float | None] = {}
        for member in candidate.members:
            score = scores.get(member)
            if candidate.override is not None:
                per_member = candidate.override.get(row["id"])
                if per_member is not None and member in per_member:
                    score = per_member[member]
            if score is not None:
                score = _as_number(score, f"rows[{position}].scores[{member!r}]")
            effective[member] = score
        available = [
            member
            for member in candidate.members
            if effective[member] is not None
            and candidate.weights.get(member, 0.0) > 0.0
        ]
        mean = _available_mean(effective, available, candidate.weights)
        if not available or len(available) < candidate.min_members:
            decision = "unavailable"
        elif (
            candidate.promotion
            and _promotion_fires(candidate, effective, verdicts)
            or mean is not None
            and mean >= candidate.fake_thresh
        ):
            decision = "flagged"
        elif mean is not None and mean <= candidate.real_thresh:
            decision = "not_flagged"
        else:
            decision = "abstained"
        decisions.append(decision)
        # Ranking uses weighted_mean_fusion semantics: no fused score below min_members.
        ranking.append(
            weighted_mean_fusion(
                effective, candidate.weights, min_members=candidate.min_members
            )
        )
    return decisions, ranking


def _validate_spec(spec: dict) -> CandidateSpec:
    if not isinstance(spec, dict):
        raise TypeError("spec must be a dict")
    name = spec.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("spec name must be a non-empty str")
    members = spec.get("members")
    if isinstance(members, tuple):
        members = list(members)
    if not isinstance(members, list) or not members:
        raise ValueError(
            f"spec {name!r}: members must be a non-empty tuple of member keys"
        )
    seen: set[str] = set()
    for member in members:
        if not isinstance(member, str) or not member:
            raise ValueError(
                f"spec {name!r}: member keys must be non-empty strings, got {member!r}"
            )
        if member not in MEMBER_KEYS:
            raise ValueError(
                f"spec {name!r}: unknown member key {member!r}; "
                f"expected one of {list(MEMBER_KEYS)}"
            )
        if member in seen:
            raise ValueError(f"spec {name!r}: duplicate member {member!r}")
        seen.add(member)
    raw_weights = spec.get("weights")
    if not isinstance(raw_weights, dict):
        raise TypeError(f"spec {name!r}: weights must be a dict")
    weights = {
        key: _as_number(value, f"spec {name!r}: weights[{key!r}]")
        for key, value in raw_weights.items()
    }
    minimum = _as_int(spec.get("min_members"), f"spec {name!r}: min_members")
    if minimum < 0:
        raise ValueError(
            f"spec {name!r}: min_members must not be negative, got {minimum}"
        )
    fake_thresh = _as_number(spec.get("fake_thresh"), f"spec {name!r}: fake_thresh")
    real_thresh = _as_number(spec.get("real_thresh"), f"spec {name!r}: real_thresh")
    if fake_thresh < real_thresh:
        raise ValueError(
            f"spec {name!r}: fake_thresh ({fake_thresh}) must not be below real_thresh "
            f"({real_thresh}); equality means no gray zone"
        )
    promotion = _as_bool(spec.get("promotion", False), f"spec {name!r}: promotion")
    override = spec.get("member_score_override")
    if override is not None and not isinstance(override, dict):
        raise ValueError(f"spec {name!r}: member_score_override must be a dict or None")
    return CandidateSpec(
        name=name,
        members=list(members),
        weights=weights,
        min_members=minimum,
        fake_thresh=fake_thresh,
        real_thresh=real_thresh,
        promotion=promotion,
        override=None if override is None else _validated_override(name, override),
    )


def _validated_override(
    name: str, override: dict
) -> dict[object, dict[str, float | None]]:
    validated: dict[object, dict[str, float | None]] = {}
    for row_id, per_member in override.items():
        if not isinstance(per_member, dict):
            raise TypeError(
                f"spec {name!r}: member_score_override[{row_id!r}] must be a dict"
            )
        validated[row_id] = {
            member: (
                None
                if score is None
                else _as_number(
                    score,
                    f"spec {name!r}: member_score_override[{row_id!r}][{member!r}]",
                )
            )
            for member, score in per_member.items()
        }
    return validated


def _row_member_maps(row: dict, position: int) -> tuple[dict, dict]:
    scores = row.get("scores")
    verdicts = row.get("verdicts")
    if not isinstance(scores, dict):
        raise TypeError(f"rows[{position}].scores must be a dict")
    if not isinstance(verdicts, dict):
        raise TypeError(f"rows[{position}].verdicts must be a dict")
    return scores, verdicts


def _available_mean(
    effective: dict[str, float | None], available: list[str], weights: dict[str, float]
) -> float | None:
    """Production combined score: weighted mean over the available members."""
    if not available:
        return None
    total_weight = sum(weights.get(member, 0.0) for member in available)
    return (
        sum(effective[member] * weights.get(member, 0.0) for member in available)
        / total_weight
    )


def _promotion_fires(
    candidate: CandidateSpec,
    effective: dict[str, float | None],
    verdicts: dict,
    *,
    promotion_ml_thresh: float = 0.0,
    screen_clear_veto: float = -1.0,
) -> bool:
    """Production rule: an included, enabled, available ML member emitted
    'suspicious_indication', respecting optional domain-gate thresholds.
    Only called with members_available >= min_members."""
    screen_score = effective.get("deepfake_screen")
    for member in candidate.members:
        if member not in ML_MEMBER_KEYS:
            continue
        if candidate.weights.get(member, 0.0) <= 0.0:
            continue  # disabled members never promote
        score = effective[member]
        if score is None:
            continue  # unavailable members never promote
        verdict = verdicts.get(member)
        if verdict is not None and not isinstance(verdict, str):
            raise ValueError(f"verdict for member {member!r} must be a str or None")
        if verdict == SUSPICIOUS_INDICATION:
            if member == "deepfake_ml":
                if score < promotion_ml_thresh:
                    continue
                if screen_score is not None and screen_score <= screen_clear_veto:
                    continue
            return True
    return False


def tpr_at_fpr_cap(decisions: list[str], labels: list[bool], fpr_cap: float) -> dict:
    """Operating metrics on DECIDED frames only (flagged/not_flagged); abstained
    and unavailable rows are excluded from the decided metrics but counted
    separately.

    Returns ``{"tpr", "fpr", "n_decided", "n_abstained", "n_unavailable",
    "meets_cap", "flag_yield_fake", "flag_yield_real"}``: tpr/fpr run over the
    decided frames of the respective class (``None`` when that class has no
    decided frame); the flag yields use the FULL class denominator (flagged /
    all frames of the class). ``meets_cap`` is True only when fpr is defined
    and does not exceed ``fpr_cap``.
    """
    cap = _validate_fpr_cap(fpr_cap)
    _validate_decisions(decisions, "decisions")
    _validate_labels(labels, "labels")
    if len(decisions) != len(labels):
        raise ValueError("decisions and labels must have the same length")
    fake_total = fake_flagged = fake_decided = 0
    real_total = real_flagged = real_decided = 0
    n_decided = n_abstained = n_unavailable = 0
    for decision, label in zip(decisions, labels, strict=True):
        if label:
            fake_total += 1
        else:
            real_total += 1
        if decision in DECIDED:
            n_decided += 1
            if label:
                fake_decided += 1
                fake_flagged += decision == "flagged"
            else:
                real_decided += 1
                real_flagged += decision == "flagged"
        elif decision == "abstained":
            n_abstained += 1
        else:
            n_unavailable += 1
    fpr = real_flagged / real_decided if real_decided else None
    return {
        "tpr": fake_flagged / fake_decided if fake_decided else None,
        "fpr": fpr,
        "n_decided": n_decided,
        "n_abstained": n_abstained,
        "n_unavailable": n_unavailable,
        "meets_cap": fpr is not None and fpr <= cap,
        "flag_yield_fake": fake_flagged / fake_total if fake_total else None,
        "flag_yield_real": real_flagged / real_total if real_total else None,
    }


def _decided_tpr_fpr(
    decisions: list[str], labels: list[bool]
) -> tuple[float | None, float | None]:
    """Decided-only (tpr, fpr) on pre-validated inputs; None when undefined."""
    fake_flagged = fake_decided = real_flagged = real_decided = 0
    for decision, label in zip(decisions, labels, strict=True):
        if decision not in DECIDED:
            continue
        if label:
            fake_decided += 1
            fake_flagged += decision == "flagged"
        else:
            real_decided += 1
            real_flagged += decision == "flagged"
    return (
        fake_flagged / fake_decided if fake_decided else None,
        real_flagged / real_decided if real_decided else None,
    )


def partial_auc(
    scores: list[float | None], labels: list[bool], fpr_max: float
) -> float | None:
    """Partial ROC AUC normalized to [0, 1] over FPR in [0, fpr_max].

    Plain standard trapezoidal partial area (the McClish correction is NOT
    applied) divided by ``fpr_max``; higher score = more fake. ``None``
    entries are skipped. Returns ``None`` when a class is missing among the
    scored rows or there are too few scores to build a curve.
    """
    if not isinstance(scores, list):
        raise TypeError("scores must be a list")
    _validate_labels(labels, "labels")
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have the same length")
    cap = _as_number(fpr_max, "fpr_max")
    if not 0.0 < cap <= 1.0:
        raise ValueError(f"fpr_max must be within (0, 1], got {cap}")
    pairs: list[tuple[float, bool]] = []
    for position, score in enumerate(scores):
        if score is None:
            continue
        pairs.append((_as_number(score, f"scores[{position}]"), bool(labels[position])))
    n_pos = sum(label for _score, label in pairs)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    fprs = [0.0]
    tprs = [0.0]
    tp = fp = 0
    ordered = sorted(pairs, key=lambda pair: pair[0], reverse=True)
    position = 0
    while position < len(ordered):
        threshold = ordered[position][0]
        while position < len(ordered) and ordered[position][0] == threshold:
            if ordered[position][1]:
                tp += 1
            else:
                fp += 1
            position += 1
        fprs.append(fp / n_neg)
        tprs.append(tp / n_pos)
    area = 0.0
    for index in range(1, len(fprs)):
        fpr_lo, tpr_lo = fprs[index - 1], tprs[index - 1]
        fpr_hi, tpr_hi = fprs[index], tprs[index]
        if fpr_hi <= cap:
            area += (fpr_hi - fpr_lo) * (tpr_lo + tpr_hi) / 2.0
            continue
        if fpr_lo < cap and fpr_hi > fpr_lo:
            tpr_at_cap = tpr_lo + (tpr_hi - tpr_lo) * (cap - fpr_lo) / (fpr_hi - fpr_lo)
            area += (cap - fpr_lo) * (tpr_lo + tpr_at_cap) / 2.0
        break
    return area / cap


def cluster_bootstrap(
    rows: list[dict],
    decisions_a: list[str],
    decisions_b: list[str],
    labels: list[bool],
    *,
    n_boot: int,
    seed: int,
    fpr_cap: float,
) -> dict:
    """Cluster bootstrap over source groups: resample groups with replacement,
    recompute decided-only tpr/fpr of both candidates per replicate.

    Diffs are candidate a minus candidate b. The 95% CI is the 2.5th/97.5th
    percentile of the replicate diffs; a replicate where either candidate has
    no decided frame of the needed class is skipped for that diff.
    Returns ``{"tpr_diff_ci95": [lo, hi], "fpr_diff_ci95": [lo, hi],
    "prob_a_beats_b_tpr": float, "n_boot": int}``; the bounds are ``None``
    when no replicate produced a defined diff (the probability is then 0.0).
    ``fpr_cap`` is validated for consistency with the operating metrics but
    does not change the resampling.
    """
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty list")
    _validate_decisions(decisions_a, "decisions_a")
    _validate_decisions(decisions_b, "decisions_b")
    _validate_labels(labels, "labels")
    n = len(rows)
    if len(decisions_a) != n or len(decisions_b) != n or len(labels) != n:
        raise ValueError(
            "rows, decisions_a, decisions_b and labels must have the same length"
        )
    _validate_fpr_cap(
        fpr_cap
    )  # validated for consistency; does not change the resampling
    replicates = _as_int(n_boot, "n_boot")
    if replicates < 1:
        raise ValueError(f"n_boot must be at least 1, got {replicates}")
    seed_value = _as_int(seed, "seed")
    group_rows = _rows_by_group(rows)
    rng = random.Random(seed_value)
    tpr_diffs: list[float] = []
    fpr_diffs: list[float] = []
    for _replicate in range(replicates):
        sampled = rng.choices(list(group_rows), k=len(group_rows))
        indices = [index for group in sampled for index in group_rows[group]]
        sub_labels = [labels[index] for index in indices]
        tpr_a, fpr_a = _decided_tpr_fpr(
            [decisions_a[index] for index in indices], sub_labels
        )
        tpr_b, fpr_b = _decided_tpr_fpr(
            [decisions_b[index] for index in indices], sub_labels
        )
        if tpr_a is not None and tpr_b is not None:
            tpr_diffs.append(tpr_a - tpr_b)
        if fpr_a is not None and fpr_b is not None:
            fpr_diffs.append(fpr_a - fpr_b)
    return {
        "tpr_diff_ci95": _percentile_ci(tpr_diffs),
        "fpr_diff_ci95": _percentile_ci(fpr_diffs),
        "prob_a_beats_b_tpr": (
            sum(diff > 0.0 for diff in tpr_diffs) / len(tpr_diffs) if tpr_diffs else 0.0
        ),
        "n_boot": replicates,
    }


def _rows_by_group(rows: list[dict]) -> dict[object, list[int]]:
    """Row indices per source group, in first-appearance group order."""
    group_rows: dict[object, list[int]] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or "source_group" not in row:
            raise ValueError(f"rows[{index}] must be a dict with a 'source_group' key")
        group = row["source_group"]
        _check_group_label(group, f"rows[{index}].source_group")
        if group not in group_rows:
            group_rows[group] = []
        group_rows[group].append(index)
    return group_rows


def _percentile_ci(values: list[float]) -> list[float | None]:
    if not values:
        return [None, None]
    low, high = np.percentile(np.asarray(values, dtype=float), [2.5, 97.5])
    return [float(low), float(high)]


def evaluate_candidates(
    rows: list[dict], specs: list[dict], *, fpr_cap: float, n_boot: int, seed: int
) -> dict:
    """Full dev evaluation: replay all specs on rows, compute per-candidate
    operating metrics and partial AUC, and bootstrap each challenger against
    the reference. Deterministic in ``seed``.

    Rows follow the :func:`load_member_rows` shape. The ranking score behind
    ``partial_auc`` is the candidate's own fused mean (``weighted_mean_fusion``
    semantics: ``None`` below ``min_members``) unless the spec carries
    ``ranking_scores``: either a per-row list aligned with ``rows`` (replaces
    the whole ranking vector) or a dict row-id -> score|None (replaces only
    the listed rows). Each challenger (``specs[1:]``) is compared with
    ``cluster_bootstrap`` against the reference (``specs[0]``); all pairs
    reuse the same seed so replicate resamples are paired.

    Returns a JSON-able dict:
    ``{"n_rows", "n_fake", "n_real", "fpr_cap", "n_boot", "seed", "reference",
    "candidates": {name: {"spec", "decision_counts", "operating",
    "partial_auc"}}, "bootstrap_vs_reference": {challenger: bootstrap}}``.
    """
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a non-empty list")
    if not isinstance(specs, list) or not specs:
        raise ValueError("specs must be a non-empty list")
    cap = _validate_fpr_cap(fpr_cap)
    replicates = _as_int(n_boot, "n_boot")
    if replicates < 1:
        raise ValueError(f"n_boot must be at least 1, got {replicates}")
    seed_value = _as_int(seed, "seed")
    candidates: dict[str, CandidateSpec] = {}
    for position, spec in enumerate(specs):
        candidate = _validate_spec(spec)
        if candidate.name in candidates:
            raise ValueError(f"duplicate candidate name {candidate.name!r}")
        candidates[candidate.name] = candidate
    labels = _labels_from_rows(rows)
    reference = candidates[specs[0]["name"]]
    decisions_by_name: dict[str, list[str]] = {}
    result_candidates: dict[str, dict] = {}
    for spec in specs:
        candidate = candidates[spec["name"]]
        decisions, fused = _replay(rows, spec)
        counts = Counter(decisions)
        result_candidates[candidate.name] = {
            "spec": _spec_summary(spec),
            "decision_counts": {decision: counts[decision] for decision in DECISIONS},
            "operating": tpr_at_fpr_cap(decisions, labels, cap),
            "partial_auc": partial_auc(_ranking_scores(rows, spec, fused), labels, cap),
        }
        decisions_by_name[candidate.name] = decisions
    bootstrap: dict[str, dict] = {}
    for spec in specs[1:]:
        challenger = candidates[spec["name"]]
        bootstrap[challenger.name] = cluster_bootstrap(
            rows,
            decisions_by_name[challenger.name],
            decisions_by_name[reference.name],
            labels,
            n_boot=replicates,
            seed=seed_value,
            fpr_cap=cap,
        )
    return {
        "n_rows": len(rows),
        "n_fake": sum(labels),
        "n_real": len(labels) - sum(labels),
        "fpr_cap": cap,
        "n_boot": replicates,
        "seed": seed_value,
        "reference": reference.name,
        "candidates": result_candidates,
        "bootstrap_vs_reference": bootstrap,
    }


def _labels_from_rows(rows: list[dict]) -> list[bool]:
    labels: list[bool] = []
    for position, row in enumerate(rows):
        if not isinstance(row, dict) or "label" not in row:
            raise ValueError(f"rows[{position}] must be a dict with a 'label' key")
        labels.append(_is_fake_label(row["label"], f"rows[{position}].label"))
    return labels


def _ranking_scores(
    rows: list[dict], spec: dict, fused: list[float | None]
) -> list[float | None]:
    """Default ranking = fused scores; spec 'ranking_scores' overrides them."""
    name = spec.get("name")
    override = spec.get("ranking_scores")
    if override is None:
        return fused
    if isinstance(override, (list, tuple)):
        if len(override) != len(rows):
            raise ValueError(
                f"spec {name!r}: ranking_scores must align with rows "
                f"({len(rows)} rows, got {len(override)} scores)"
            )
        return [
            None
            if value is None
            else _as_number(value, f"spec {name!r}: ranking_scores[{position}]")
            for position, value in enumerate(override)
        ]
    if isinstance(override, dict):
        result = list(fused)
        index_by_id: dict[object, int] = {}
        for position, row in enumerate(rows):
            index_by_id[row["id"]] = position
        for row_id, value in override.items():
            if row_id not in index_by_id:
                raise ValueError(
                    f"spec {name!r}: ranking_scores references unknown row id {row_id!r}"
                )
            result[index_by_id[row_id]] = (
                None
                if value is None
                else _as_number(value, f"spec {name!r}: ranking_scores[{row_id!r}]")
            )
        return result
    raise ValueError(f"spec {name!r}: ranking_scores must be a list, tuple or dict")


def _spec_summary(spec: dict) -> dict:
    """Compact JSON-able echo of a validated spec (per-row overrides excluded)."""
    return {
        "name": spec.get("name"),
        "members": list(spec.get("members") or ()),
        "weights": dict(spec.get("weights") or {}),
        "min_members": spec.get("min_members"),
        "fake_thresh": spec.get("fake_thresh"),
        "real_thresh": spec.get("real_thresh"),
        "promotion": spec.get("promotion", False),
        "has_member_score_override": spec.get("member_score_override") is not None,
        "has_ranking_scores": spec.get("ranking_scores") is not None,
    }
