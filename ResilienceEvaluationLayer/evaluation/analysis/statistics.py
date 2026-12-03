"""Numerical summaries for offline model analysis."""
from __future__ import annotations
from typing import Dict, Sequence
import numpy as np

def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def cosine_distance(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    return 1.0 - cosine_similarity(vec_a, vec_b)


def pearson_corr(values_a: Sequence[float], values_b: Sequence[float]) -> float:
    if len(values_a) != len(values_b) or len(values_a) == 0:
        return 0.0
    a = np.asarray(values_a, dtype=np.float32)
    b = np.asarray(values_b, dtype=np.float32)
    a_std = float(a.std())
    b_std = float(b.std())
    if a_std <= 0.0 or b_std <= 0.0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _rank_array(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.zeros(len(arr), dtype=np.float32)
    i = 0
    while i < len(arr):
        j = i
        while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = rank
        i = j + 1
    return ranks


def spearman_corr(values_a: Sequence[float], values_b: Sequence[float]) -> float:
    if len(values_a) != len(values_b) or len(values_a) == 0:
        return 0.0
    ranks_a = _rank_array(values_a)
    ranks_b = _rank_array(values_b)
    return pearson_corr(ranks_a, ranks_b)


def binary_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    if len(labels) != len(scores) or len(labels) == 0:
        return 0.0
    positives = [(score, label) for score, label in zip(scores, labels) if int(label) == 1]
    negatives = [(score, label) for score, label in zip(scores, labels) if int(label) == 0]
    if not positives or not negatives:
        return 0.0
    wins = 0.0
    total = 0.0
    for pos_score, _ in positives:
        for neg_score, _ in negatives:
            total += 1.0
            if pos_score > neg_score:
                wins += 1.0
            elif pos_score == neg_score:
                wins += 0.5
    if total <= 0.0:
        return 0.0
    return float(wins / total)


def mean_and_std(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "count": 0}
    arr = np.asarray(values, dtype=np.float32)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "count": int(arr.size),
    }
