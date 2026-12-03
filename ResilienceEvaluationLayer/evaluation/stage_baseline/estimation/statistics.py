"""StageBaseline statistics."""
from __future__ import annotations
import logging
import math
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple
import numpy as np


logger = logging.getLogger(__name__)


def _median_positive(values: Iterable[float], default: float) -> float:
    arr = np.asarray([v for v in values if v is not None and v > 0], dtype=np.float64)
    if arr.size == 0:
        return float(default)
    return float(np.median(arr))


def _median(values: Iterable[float], default: float) -> float:
    arr = np.asarray(
        [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))],
        dtype=np.float64,
    )
    if arr.size == 0:
        return float(default)
    return float(np.median(arr))


def _normalized_trajectory_provenance(
    provenance: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    normalized: Dict[str, Dict[str, Any]] = {}
    for trajectory_id, raw in provenance.items():
        if not isinstance(raw, Mapping):
            continue
        raw_seed = raw.get("seed")
        try:
            seed = int(raw_seed) if raw_seed is not None else None
        except (TypeError, ValueError):
            seed = None
        normalized[str(trajectory_id)] = {
            "episode_id": str(raw.get("episode_id", "")),
            "seed": seed,
            "source_hash": str(raw.get("source_hash", "")),
        }
    return normalized


def _duplicate_episode_seed_records(
    provenance: Mapping[str, Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Return calibration cells represented by multiple trajectory ids."""

    by_cell: Dict[Tuple[str, int], set[str]] = defaultdict(set)
    for trajectory_id, raw in provenance.items():
        if not isinstance(raw, Mapping):
            continue
        episode_id = str(raw.get("episode_id", ""))
        raw_seed = raw.get("seed")
        if not episode_id or raw_seed is None:
            continue
        try:
            seed = int(raw_seed)
        except (TypeError, ValueError):
            continue
        by_cell[(episode_id, seed)].add(str(trajectory_id))
    return [
        {
            "episode_id": episode_id,
            "seed": seed,
            "trajectory_ids": sorted(trajectory_ids),
        }
        for (episode_id, seed), trajectory_ids in sorted(by_cell.items())
        if len(trajectory_ids) > 1
    ]


def _recovery_sufficient_statistics(values: np.ndarray) -> Dict[str, Any]:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("recovery samples must be a two-dimensional matrix")
    return {
        "n_samples": int(matrix.shape[0]),
        "sum": np.sum(matrix, axis=0).tolist(),
        "sum_outer": (matrix.T @ matrix).tolist(),
    }


def _oas_from_sufficient_statistics(
    stats: Mapping[str, Any],
) -> Tuple[List[float], List[List[float]], float, int, Optional[float]]:
    """Recompute mean and OAS covariance from exact additive moments."""

    n_samples = int(stats.get("n_samples", 0) or 0)
    vector_sum = np.asarray(stats.get("sum", []), dtype=np.float64)
    outer_sum = np.asarray(stats.get("sum_outer", []), dtype=np.float64)
    dimensions = int(vector_sum.size)
    if dimensions <= 0 or outer_sum.shape != (dimensions, dimensions):
        raise ValueError("invalid recovery sufficient-statistics shape")
    if n_samples <= 0:
        mean = np.zeros(dimensions, dtype=np.float64)
        covariance = np.zeros((dimensions, dimensions), dtype=np.float64)
        shrinkage = 1.0
    else:
        mean = vector_sum / float(n_samples)
        empirical = outer_sum / float(n_samples) - np.outer(mean, mean)
        empirical = 0.5 * (empirical + empirical.T)
        # Remove only floating-point negative noise; empirical second moments
        # are positive semidefinite by construction.
        eigenvalues, eigenvectors = np.linalg.eigh(empirical)
        if np.any(eigenvalues < 0.0):
            empirical = (
                eigenvectors
                @ np.diag(np.maximum(eigenvalues, 0.0))
                @ eigenvectors.T
            )
        if n_samples < 2:
            covariance = np.zeros((dimensions, dimensions), dtype=np.float64)
            shrinkage = 1.0
        else:
            mu = float(np.trace(empirical)) / float(dimensions)
            alpha = float(np.mean(empirical**2))
            denominator = (float(n_samples) + 1.0) * (
                alpha - (mu * mu) / float(dimensions)
            )
            if denominator <= 0.0 or not math.isfinite(denominator):
                shrinkage = 1.0
            else:
                shrinkage = min(
                    1.0,
                    max(0.0, (alpha + mu * mu) / denominator),
                )
            covariance = (1.0 - shrinkage) * empirical
            covariance.flat[:: dimensions + 1] += shrinkage * mu
    rank = int(np.linalg.matrix_rank(covariance))
    if rank < dimensions:
        condition = None
    else:
        candidate = float(np.linalg.cond(covariance))
        condition = candidate if math.isfinite(candidate) else None
    return (
        mean.tolist(),
        covariance.tolist(),
        float(shrinkage),
        rank,
        condition,
    )
