"""Contrast arithmetic: pairing, fold-local standardization, subject contrasts, shift geometry.

These are the numerical primitives 1B exercises on synthetic data and 1C (and the geometry gate)
apply to real night vectors. Nothing here knows about EEG, encoders or files: the input is a
``(subject, condition, lead)`` grid of vectors and the output is vectors and scalars.

Two conventions hold throughout, and the index order is the load-bearing one:

* conditions are indexed ``t = 0`` placebo, ``t = 1`` treatment;
* leads are indexed ``l = 0`` F (Fpz-Cz), ``l = 1`` P (Pz-Oz).

So a paired array has shape ``(n_subjects, 2, 2, n_dims)`` indexed ``x[i, t, l]``, matching the
``x(i, t, l)`` of the design document. The lead index doubles as the multiplier on the lead shift in
the corrected scoring rule in ``evaluate.py`` — F is the reference lead and receives no correction.

Fitting is fold-local by construction: every function that estimates something (``Standardizer``,
``fit_shifts``) takes an explicitly selected subset of subjects, and ``Fold`` refuses a training set
that contains its own held-out subject. Nothing reaches for a global mean.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from leadshift import LEADS

# t = 0, 1. The condition labels the telemetry loader reports.
CONDITIONS = ("placebo", "temazepam")
LEAD_INDEX = {lead: i for i, lead in enumerate(LEADS)}
CONDITION_INDEX = {cond: i for i, cond in enumerate(CONDITIONS)}

# Norms at or below this count as zero: a cosine or a projection against such a vector is
# undefined and is reported as missing with a reason rather than returned as a number.
ZERO_TOL = 1e-12

PAIR_KEYS = ("subject_id", "condition", "lead")


# --------------------------------------------------------------------------- pairing


@dataclass(frozen=True)
class PairedSet:
    """A complete ``(subject, condition, lead)`` grid of night vectors.

    ``exclusions`` records subjects that were dropped while building the set, as
    ``(subject_id, reason)`` pairs, so a run can report its own denominators.
    """

    subjects: tuple[str, ...]
    x: np.ndarray
    exclusions: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.x.ndim != 4 or self.x.shape[1:3] != (2, 2):
            raise ValueError(f"expected (n, 2, 2, D) vectors, got shape {self.x.shape}")
        if self.x.shape[0] != len(self.subjects):
            raise ValueError(f"{len(self.subjects)} subjects but {self.x.shape[0]} rows")
        if len(set(self.subjects)) != len(self.subjects):
            raise ValueError("duplicate subject ids in a paired set")

    @property
    def n_dims(self) -> int:
        return int(self.x.shape[-1])

    def select(self, subjects) -> PairedSet:
        """Subset by subject id, preserving this set's order. Unknown ids are rejected."""
        wanted = list(subjects)
        unknown = sorted(set(wanted) - set(self.subjects))
        if unknown:
            raise KeyError(f"subjects not in this paired set: {unknown}")
        keep = [i for i, s in enumerate(self.subjects) if s in set(wanted)]
        return PairedSet(tuple(self.subjects[i] for i in keep), self.x[keep], self.exclusions)

    def subject(self, subject_id: str) -> np.ndarray:
        """One subject's ``(2, 2, D)`` block, indexed ``[condition, lead]``."""
        return self.x[self.subjects.index(subject_id)]

    def observations(self) -> np.ndarray:
        """All night vectors as ``(n_subjects * 4, D)`` — the rows a standardizer is fitted on."""
        return self.x.reshape(-1, self.n_dims)


def paired_set(frame, vectors, *, drop_incomplete: bool = False) -> PairedSet:
    """Build a :class:`PairedSet` from long-form keys and row-aligned vectors.

    ``frame`` needs ``subject_id``, ``condition`` and ``lead`` columns. Broken pairing is rejected
    explicitly rather than averaged over: duplicate keys always raise, because a duplicate means two
    different vectors claim the same cell and no silent choice between them is defensible. A subject
    missing a cell, or carrying a non-finite vector, raises as well unless ``drop_incomplete`` is
    set, in which case that whole subject is dropped and the reason recorded in ``exclusions`` —
    never the single cell, since a partial subject cannot form a paired contrast.
    """
    frame = pd.DataFrame(frame).reset_index(drop=True)
    vectors = np.asarray(vectors, dtype=np.float64)

    missing_cols = [c for c in PAIR_KEYS if c not in frame.columns]
    if missing_cols:
        raise ValueError(f"frame is missing required columns {missing_cols}")
    if len(frame) != len(vectors):
        raise ValueError(f"{len(frame)} key rows but {len(vectors)} vectors")
    if vectors.ndim != 2:
        raise ValueError(f"expected (M, D) vectors, got shape {vectors.shape}")

    bad_cond = sorted(set(frame["condition"]) - set(CONDITIONS))
    bad_lead = sorted(set(frame["lead"]) - set(LEADS))
    if bad_cond or bad_lead:
        raise ValueError(f"unknown condition labels {bad_cond} or lead codes {bad_lead}")

    dup = frame.duplicated(subset=list(PAIR_KEYS), keep=False)
    if dup.any():
        keys = sorted({tuple(r) for r in frame.loc[dup, list(PAIR_KEYS)].to_numpy()})
        raise ValueError(f"duplicate (subject, condition, lead) keys: {keys}")

    finite = np.isfinite(vectors).all(axis=1)
    reasons: dict[str, str] = {}
    counts = frame.groupby("subject_id").size()
    # After the duplicate check a count of 4 is exactly the full 2x2 grid.
    for subject, n in counts.items():
        if n != 4:
            reasons[str(subject)] = f"incomplete grid: {n} of 4 (subject, condition, lead) cells"
    for subject in sorted(set(frame.loc[~finite, "subject_id"])):
        reasons.setdefault(str(subject), "non-finite vector")

    if reasons and not drop_incomplete:
        raise ValueError(f"broken pairing: {sorted(reasons.items())}")

    subjects = tuple(s for s in sorted(counts.index.astype(str)) if s not in reasons)
    if not subjects:
        raise ValueError("no subject has a complete, finite (condition, lead) grid")

    x = np.empty((len(subjects), 2, 2, vectors.shape[1]), dtype=np.float64)
    position = {
        (str(s), str(c), str(ll)): i
        for i, (s, c, ll) in enumerate(frame[list(PAIR_KEYS)].itertuples(index=False, name=None))
    }
    for i, subject in enumerate(subjects):
        for cond, t in CONDITION_INDEX.items():
            for lead, j in LEAD_INDEX.items():
                x[i, t, j] = vectors[position[(subject, cond, lead)]]
    return PairedSet(subjects, x, tuple(sorted(reasons.items())))


# --------------------------------------------------------------------------- folds


@dataclass(frozen=True)
class Fold:
    """One leave-one-subject-out fold. Rejects a training set containing its own held-out id."""

    train: tuple[str, ...]
    test: str

    def __post_init__(self) -> None:
        if self.test in self.train:
            raise ValueError(f"held-out subject {self.test!r} is also in the training set")
        if len(set(self.train)) != len(self.train):
            raise ValueError("duplicate subject ids in a training set")
        if not self.train:
            raise ValueError("empty training set")


def loso_folds(subjects) -> tuple[Fold, ...]:
    """Leave-one-subject-out folds over ``subjects``, in sorted order."""
    ordered = sorted(subjects)
    if len(set(ordered)) != len(ordered):
        raise ValueError("duplicate subject ids")
    if len(ordered) < 2:
        raise ValueError("leave-one-subject-out needs at least 2 subjects")
    return tuple(Fold(tuple(s for s in ordered if s != held), held) for held in ordered)


# --------------------------------------------------------------------------- standardization


@dataclass(frozen=True)
class Standardizer:
    """Per-coordinate centre and scale fitted on training observations only.

    Zero-variance coordinates are dropped rather than scaled, so ``apply`` may return fewer
    dimensions than it was given. ``keep`` records which coordinates survived.
    """

    mean: np.ndarray
    scale: np.ndarray
    keep: np.ndarray

    @property
    def n_dropped(self) -> int:
        return int((~self.keep).sum())

    def apply(self, x) -> np.ndarray:
        """Standardize along the last axis. Shape is preserved except for dropped coordinates."""
        x = np.asarray(x, dtype=np.float64)
        if x.shape[-1] != len(self.keep):
            raise ValueError(f"expected {len(self.keep)} coordinates, got {x.shape[-1]}")
        return ((x - self.mean) / self.scale)[..., self.keep]


def fit_standardizer(observations) -> Standardizer:
    """Fit centre and scale on ``(M, D)`` training observations.

    Population standard deviation (``ddof=0``) is used: this is a coordinate rescaling, not an
    estimate of a population parameter, and ddof would only add a constant factor.
    """
    obs = np.asarray(observations, dtype=np.float64)
    if obs.ndim != 2:
        raise ValueError(f"expected (M, D) observations, got shape {obs.shape}")
    mean = obs.mean(axis=0)
    scale = obs.std(axis=0)
    keep = scale > ZERO_TOL
    # Dropped coordinates still need a non-zero divisor so apply() stays finite before masking.
    return Standardizer(mean, np.where(keep, scale, 1.0), keep)


# --------------------------------------------------------------------------- contrasts


@dataclass(frozen=True)
class Contrasts:
    """Per-subject contrasts, each ``(n_subjects, D)``.

    ``d`` is the lead shift (P minus F, averaged over conditions), ``m`` the treatment shift
    (treatment minus placebo, averaged over leads) and ``h`` their interaction. With one night per
    condition and two leads, ``h`` is exactly identified and carries no residual degrees of
    freedom, so a single subject's ``h`` cannot be separated from that subject's night noise: use
    it only through :func:`spread`, as an across-subject dispersion.
    """

    d: np.ndarray
    m: np.ndarray
    h: np.ndarray


def subject_contrasts(x) -> Contrasts:
    """``(n, 2, 2, D)`` night vectors -> per-subject ``d``, ``m`` and ``h``."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 4 or x.shape[1:3] != (2, 2):
        raise ValueError(f"expected (n, 2, 2, D) vectors, got shape {x.shape}")
    d = (x[:, :, 1, :] - x[:, :, 0, :]).mean(axis=1)
    m = (x[:, 1, :, :] - x[:, 0, :, :]).mean(axis=1)
    h = (x[:, 1, 1, :] - x[:, 1, 0, :]) - (x[:, 0, 1, :] - x[:, 0, 0, :])
    return Contrasts(d, m, h)


def fit_shifts(x_train) -> tuple[np.ndarray, np.ndarray]:
    """Training-subject mean shifts ``(D, M)`` from a ``(n_train, 2, 2, D)`` block."""
    c = subject_contrasts(x_train)
    return c.d.mean(axis=0), c.m.mean(axis=0)


# --------------------------------------------------------------------------- geometry


def norm(v) -> float:
    return float(np.linalg.norm(np.asarray(v, dtype=np.float64)))


def cosine(a, b) -> tuple[float, str | None]:
    """``(cos, None)``, or ``(nan, reason)`` when the cosine is undefined.

    A zero-length vector has no direction, so the cosine against it is missing rather than zero.
    Callers must propagate the reason; silently substituting 0.0 would read as "orthogonal".
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    na, nb = norm(a), norm(b)
    zero = [name for name, n in (("first", na), ("second", nb)) if n <= ZERO_TOL]
    if zero:
        return float("nan"), f"undefined cosine: {' and '.join(zero)} vector has zero norm"
    return float(np.dot(a, b) / (na * nb)), None


def project_out(x, v) -> tuple[np.ndarray, str | None]:
    """Component of ``x`` orthogonal to ``v``, with a reason when ``v`` has no direction.

    When ``v`` is zero the projection is the identity, which is a defensible return value but a
    misleading silence, so the reason is reported alongside it.
    """
    x = np.asarray(x, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    nv = norm(v)
    if nv <= ZERO_TOL:
        return x.copy(), "no projection applied: the direction vector has zero norm"
    unit = v / nv
    return x - np.tensordot(x @ unit, unit, axes=0), None


def spread(vectors) -> float:
    """Across-subject dispersion: the root of the summed per-coordinate variance.

    This is the only admissible summary of ``h`` — a ratio of spreads compares the size of the
    interaction with the size of the lead shift without claiming any single subject's value.
    """
    v = np.asarray(vectors, dtype=np.float64)
    if v.ndim != 2:
        raise ValueError(f"expected (n, D) vectors, got shape {v.shape}")
    return float(np.sqrt(v.var(axis=0, ddof=0).sum()))


def geometry(lead_shift, treatment_shift) -> dict:
    """The geometry-gate summary for one representation: norms, their ratio and ``cos(D, M)``."""
    cos, reason = cosine(lead_shift, treatment_shift)
    norm_d, norm_m = norm(lead_shift), norm(treatment_shift)
    return {
        "norm_lead_shift": norm_d,
        "norm_treatment_shift": norm_m,
        "norm_ratio": norm_d / norm_m if norm_m > ZERO_TOL else float("nan"),
        "cos_lead_treatment": cos,
        "reason": reason,
    }


def sign_flip_null(subject_contrasts, rng, n_draws: int = 2000):
    """Noise floor for the norm of a mean shift, by flipping each subject's contrast sign.

    The norm of a mean vector is biased upward: with 16 subjects in 200 dimensions, pure noise
    produces a mean of non-zero length, so ``||M|| > 0`` is not by itself evidence of a treatment
    shift. Negating a subject's contrast is exactly what swapping that subject's two condition
    labels does, so the distribution of ``||mean of +/- c_i||`` is the paired null for this
    statistic, computed without permuting anything across subjects.

    Returns the ``(n_draws,)`` null norms.
    """
    c = np.asarray(subject_contrasts, dtype=np.float64)
    signs = rng.choice([-1.0, 1.0], size=(n_draws, len(c)))
    return np.linalg.norm(signs @ c / len(c), axis=1)
