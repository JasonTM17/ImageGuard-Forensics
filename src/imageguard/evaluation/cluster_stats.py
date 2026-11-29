"""Cluster-level resampling statistics for grouped (clustered) data.

Frames sampled from the same source (video, capture session, dataset batch)
are not independent, so uncertainty must be resampled at the GROUP level,
never at the value level:

- ``cluster_bootstrap_ci`` resamples group keys with replacement (as many
  draws per replicate as there are input groups), pools the values of the
  drawn groups — a group drawn twice contributes its values twice — applies
  the statistic to each pooled sample, and reports the percentile 95%
  interval of the replicate statistics. Deterministic given ``seed``.
- ``leave_one_group_out`` recomputes the statistic with each group removed
  in turn. Exact, no randomness.

Pure numpy + stdlib. Inputs are validated and errors are raised — TypeError
for wrong argument types (same convention as ``enhance_bootstrap``),
ValueError for invalid values or degenerate inputs. No silent fallback.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

__all__ = ["cluster_bootstrap_ci", "leave_one_group_out"]

Statistic = Callable[[np.ndarray], float]


def _validate_statistic(statistic: object) -> None:
    if not callable(statistic):
        raise TypeError("statistic must be callable")


def _validated_groups(
    values_by_group: Mapping[str, Sequence[float]],
) -> tuple[list[str], list[np.ndarray]]:
    """Validate the group mapping; return keys in insertion order + float64 arrays."""
    if not isinstance(values_by_group, Mapping):
        raise TypeError(
            "values_by_group must be a mapping of group -> sequence of floats"
        )
    keys = list(values_by_group)
    if not keys:
        raise ValueError("values_by_group must contain at least one group")
    arrays: list[np.ndarray] = []
    for key in keys:
        raw = values_by_group[key]
        if isinstance(raw, (str, bytes)) or not isinstance(raw, (Sequence, np.ndarray)):
            raise TypeError(f"group {key!r} values must be a sequence of floats")
        if len(raw) == 0:
            raise ValueError(f"group {key!r} has no values")
        pool = np.empty(len(raw), dtype=np.float64)
        for position, value in enumerate(raw):
            if isinstance(value, bool) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                # Element values are a value-level contract (bool/non-numeric
                # rejected as ValueError, see module docstring) — not a type error.
                raise ValueError(  # noqa: TRY004
                    f"group {key!r} contains a non-numeric value at position "
                    f"{position}: {value!r}"
                )
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(
                    f"group {key!r} contains a non-finite value at position "
                    f"{position}: {numeric!r}"
                )
            pool[position] = numeric
        arrays.append(pool)
    return keys, arrays


def _validate_n_boot(n_boot: int) -> int:
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)):
        raise TypeError("n_boot must be an integer")
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    return int(n_boot)


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")
    if seed < 0:
        raise ValueError("seed must be non-negative")
    return int(seed)


def _apply_statistic(statistic: Statistic, pooled: np.ndarray, context: str) -> float:
    """Run statistic(pooled) and coerce to a finite float, or raise ValueError."""
    value = statistic(pooled)
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"statistic must return a real number ({context}); got {value!r}"
        ) from error
    if not math.isfinite(numeric):
        raise ValueError(
            f"statistic returned a non-finite value ({context}): {numeric!r}"
        )
    return numeric


def cluster_bootstrap_ci(
    values_by_group: Mapping[str, Sequence[float]],
    statistic: Statistic,
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Percentile cluster bootstrap for an arbitrary statistic over grouped values.

    Each replicate draws ``len(values_by_group)`` group keys WITH replacement
    (keys are indexed in dict insertion order), pools the drawn groups' values
    — a group drawn twice contributes its values twice, so a group's values
    always move together — and evaluates ``statistic(pooled_values)`` where
    ``pooled_values`` is a 1-D float64 numpy array.

    Returns ``{"ci95": [lo, hi], "mean": float, "min": float, "max": float,
    "n_boot": int}`` where ``ci95`` is the [2.5%, 97.5%] percentile interval
    of the ``n_boot`` replicate statistics and ``mean``/``min``/``max``
    summarize the same replicate statistics (not the raw values).

    Deterministic: the random stream is ``np.random.default_rng(seed)`` and is
    created and fully consumed inside this call; the same input and seed give
    bit-identical results.

    Raises:
        TypeError: non-mapping ``values_by_group``, non-sequence group values,
            non-callable statistic, non-integer ``n_boot``/``seed``.
        ValueError: empty mapping, empty group, non-numeric/non-finite values
            (bool included), fewer than 2 groups (a single cluster cannot
            express resampling uncertainty), ``n_boot < 1``, negative ``seed``,
            or a statistic returning a non-real/non-finite number.
    """
    _validate_statistic(statistic)
    keys, arrays = _validated_groups(values_by_group)
    if len(keys) < 2:
        raise ValueError(
            f"cluster bootstrap needs at least 2 groups, got {len(keys)}: "
            "resampling a single cluster cannot quantify uncertainty"
        )
    n_boot = _validate_n_boot(n_boot)
    seed = _validate_seed(seed)

    rng = np.random.default_rng(seed)
    n_groups = len(keys)
    stats = np.empty(n_boot, dtype=np.float64)
    for replicate in range(n_boot):
        drawn = rng.integers(0, n_groups, size=n_groups)
        pooled = np.concatenate([arrays[index] for index in drawn])
        stats[replicate] = _apply_statistic(statistic, pooled, f"replicate {replicate}")

    low, high = (float(bound) for bound in np.percentile(stats, [2.5, 97.5]))
    return {
        "ci95": [low, high],
        "mean": float(np.mean(stats)),
        "min": float(np.min(stats)),
        "max": float(np.max(stats)),
        "n_boot": n_boot,
    }


def leave_one_group_out(
    values_by_group: Mapping[str, Sequence[float]],
    statistic: Statistic,
) -> dict[str, float]:
    """Statistic recomputed with each group removed in turn. Exact, no randomness.

    Returns ``{group: statistic(pooled values of all other groups)}``; each
    held-out pool is passed to ``statistic`` as a 1-D float64 numpy array
    (groups concatenated in dict insertion order minus the held-out group).

    Raises:
        TypeError: non-mapping ``values_by_group``, non-sequence group values,
            non-callable statistic.
        ValueError: empty mapping, empty group, non-numeric/non-finite values
            (bool included), fewer than 2 groups (removing the only group
            would leave no values), or a statistic returning a non-real/
            non-finite number.
    """
    _validate_statistic(statistic)
    keys, arrays = _validated_groups(values_by_group)
    if len(keys) < 2:
        raise ValueError(
            f"leave_one_group_out needs at least 2 groups, got {len(keys)}: "
            "removing the only group would leave no values"
        )
    result: dict[str, float] = {}
    for position, key in enumerate(keys):
        pooled = np.concatenate(
            [array for index, array in enumerate(arrays) if index != position]
        )
        result[key] = _apply_statistic(statistic, pooled, f"leave-{key!r}-out pool")
    return result
