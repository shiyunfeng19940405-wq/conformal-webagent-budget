"""Stable per-record ranking with duplicate-positive UID support."""
import numpy as np


def validate_pool(pool):
    if not pool:
        raise ValueError("Empty scored pool")
    if any(len(row) != 5 for row in pool):
        raise ValueError("Score rows must be uid/model/label/retrieval/rank")
    a = np.array([[r[1], r[2], r[3], r[4]] for r in pool], dtype=float)
    if not np.isfinite(a).all() or not np.isin(a[:, 1], [0, 1]).all() or (a[:, 3] < 1).any() or (a[:, 3] != np.floor(a[:, 3])).any():
        raise ValueError("Invalid score, label or rank")
    if len({r[0] for r in pool if r[2] == 1}) != 1:
        raise ValueError("Scored element step must have one positive UID")
    labels = {}
    for row in pool:
        if row[0] in labels and labels[row[0]] != row[2]:
            raise ValueError("Conflicting duplicate UID labels")
        labels[row[0]] = row[2]


def zscore(values):
    a = np.asarray(values, dtype=float)
    if len(a) < 2:
        return np.zeros_like(a)
    scale = a.std(ddof=1)
    return (a - a.mean()) / scale if scale > 0 else np.zeros_like(a)


def fusion_values(pool):
    return .5 * zscore([r[1] for r in pool]) + .5 * zscore([r[3] for r in pool])


def rank_rr(labels, scores, cap=50):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if labels.shape != scores.shape or scores.ndim != 1 or not np.isfinite(scores).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid ranking arrays")
    order = np.argsort(-scores, kind="stable")
    positions = np.flatnonzero(labels[order] == 1)
    if len(positions) == 0:
        return 0.0
    rank = int(positions[0]) + 1
    return 1 / rank if cap is None or rank <= cap else 0.0


def pool_rr(pool, scorer="model", cap=50):
    validate_pool(pool)
    values = fusion_values(pool) if scorer == "fusion" else [r[1 if scorer == "model" else 3] for r in pool]
    return rank_rr([r[2] for r in pool], values, cap)
