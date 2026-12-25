"""Array operations. Example: cosine([1,0], [0,1]) returns 0."""

import numpy as np


def paired_mean_difference(a, b):
    """Mean of a-b across aligned rows of equal shape."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or not a.ndim or not len(a):
        raise ValueError("Expected paired rows")
    return (a - b).mean(axis=0)


def cosine(a, b):
    """Cosine of equal-length vectors. Undefined for zero norms."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("Expected vectors of equal length")
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return np.nan if min(na, nb) <= 1e-12 else float(a @ b / (na * nb))


def decompose(x, direction):
    """Parallel and residual components along one vector on the last axis. Zero gives (0,x)."""
    x, v = np.asarray(x, float), np.asarray(direction, float)
    if v.ndim != 1 or x.shape[-1:] != v.shape:
        raise ValueError("Expected matching last dimension")
    n = np.linalg.norm(v)
    along = np.zeros_like(x) if n <= 1e-12 else np.expand_dims(x @ (v / n), -1) * (v / n)
    return along, x - along
