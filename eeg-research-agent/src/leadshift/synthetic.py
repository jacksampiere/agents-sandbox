"""The synthetic generator for the 1B controls.

The design document's model, with the same symbols:

    x(i, t, l) = b_i + t a u + l c v + n_it + e_itl

``b`` is a per-subject offset, ``n`` a night noise shared by both leads of a night, ``e`` a
lead-specific noise, ``a u`` the treatment shift and ``c v`` the lead shift. ``u`` and ``v`` are
unit vectors with a specified cosine, built from orthogonal basis coordinates so the requested
geometry is exact rather than approximate.

This module knows the truth. The estimators in ``contrasts.py`` and ``evaluate.py`` receive only
``x`` and the keys an observer would have, which is what makes the controls meaningful: a check
passes because the arithmetic recovers a planted quantity, not because both sides share a formula.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from leadshift import LEADS
from leadshift.contrasts import CONDITIONS, PairedSet

SEED = 41
N_SUBJECTS = 64
N_DIMS = 16


def unit_pair(n_dims: int, cos_uv: float) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors ``(u, v)`` with ``cos(u, v) == cos_uv``, from two orthogonal coordinates.

    ``v`` is the first basis vector and ``u = cos * e0 + sin * e1``. At ``cos_uv = 1`` the two
    coincide, which is the parallel-effects failure case.
    """
    if not -1.0 <= cos_uv <= 1.0:
        raise ValueError(f"cos_uv must lie in [-1, 1], got {cos_uv}")
    if n_dims < 2:
        raise ValueError("need at least 2 coordinates to place two directions")
    v = np.zeros(n_dims)
    v[0] = 1.0
    u = np.zeros(n_dims)
    u[0] = cos_uv
    u[1] = np.sqrt(max(0.0, 1.0 - cos_uv**2))
    return u, v


@dataclass(frozen=True)
class Synthetic:
    """Observations plus the parameters that produced them."""

    pairs: PairedSet
    u: np.ndarray
    v: np.ndarray
    a: float
    c: float
    cos_uv: float
    night_sd: float
    lead_sd: float
    seed: int

    @property
    def treatment_shift(self) -> np.ndarray:
        """The planted ``a u``, which ``fit_shifts`` must recover as ``M`` in the noise-free case."""
        return self.a * self.u

    @property
    def lead_shift(self) -> np.ndarray:
        """The planted ``c v``, recovered as ``D``."""
        return self.c * self.v


def generate(
    *,
    n_subjects: int = N_SUBJECTS,
    n_dims: int = N_DIMS,
    a: float = 1.0,
    c: float = 2.0,
    cos_uv: float = 0.0,
    night_sd: float = 0.0,
    lead_sd: float = 0.0,
    seed: int = SEED,
) -> Synthetic:
    """Draw one synthetic cohort. Defaults are the orthogonal, noise-free case of the 1B table."""
    rng = np.random.default_rng(seed)
    u, v = unit_pair(n_dims, cos_uv)

    # Draw order is fixed so a given seed always yields the same cohort.
    b = rng.standard_normal((n_subjects, 1, 1, n_dims))
    night = night_sd * rng.standard_normal((n_subjects, 2, 1, n_dims))
    lead = lead_sd * rng.standard_normal((n_subjects, 2, 2, n_dims))

    t = np.array([0.0, 1.0]).reshape(1, 2, 1, 1)
    l_idx = np.array([0.0, 1.0]).reshape(1, 1, 2, 1)
    x = b + t * (a * u) + l_idx * (c * v) + night + lead

    subjects = tuple(f"S-{i:02d}" for i in range(n_subjects))
    return Synthetic(PairedSet(subjects, x), u, v, a, c, cos_uv, night_sd, lead_sd, seed)


def long_form(pairs: PairedSet) -> tuple[pd.DataFrame, np.ndarray]:
    """Flatten a paired set back to ``(keys frame, (M, D) vectors)``.

    The inverse of :func:`leadshift.contrasts.paired_set`, so the pairing guards can be exercised
    on deliberately corrupted keys built from a known-good cohort.
    """
    rows, vectors = [], []
    for i, subject in enumerate(pairs.subjects):
        for t, condition in enumerate(CONDITIONS):
            for j, lead in enumerate(LEADS):
                rows.append({"subject_id": subject, "condition": condition, "lead": lead})
                vectors.append(pairs.x[i, t, j])
    return pd.DataFrame(rows), np.stack(vectors)
