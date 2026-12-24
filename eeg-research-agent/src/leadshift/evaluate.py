"""The blinded paired task: view construction, the raw and corrected scoring rules, credit.

One excluded subject yields four views. A view pairs that subject's placebo night observed on one
lead with the treatment night observed on another, so ``FP`` means "placebo seen on F, treatment
seen on P". ``FF`` and ``PP`` match leads; ``FP`` and ``PF`` switch them, which is the comparison
the study is about.

The split of knowledge is the point of this module. :func:`make_views` holds the condition labels
and the presentation order; the scorer is handed two feature vectors and their two lead ids and
nothing else, so it cannot read the answer off chronology, position or a file name. Credit is
awarded afterwards, by the evaluator, from the key the view kept to itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from leadshift import contrasts
from leadshift.contrasts import LEAD_INDEX, ZERO_TOL, norm

# Each name is (placebo lead, treatment lead) — a mapping known only inside the evaluator.
VIEWS = ("FF", "PP", "FP", "PF")
VIEW_KIND = {"FF": "same", "PP": "same", "FP": "switched", "PF": "switched"}

# Scores this close to zero are a tie. It sits above float noise in a dot product of standardized
# vectors but far below any real separation, so an exact cancellation (the corrected rule on a
# same-lead view of identical nights) reads as a tie rather than as an arbitrary win.
TIE_TOL = 1e-12


@dataclass(frozen=True)
class View:
    """Two nights of one subject, presented in a recorded random order.

    ``first``/``second`` and their leads are everything a scorer may see. ``treatment_first`` is the
    evaluator's key and must not be passed to a scoring rule.
    """

    name: str
    first: np.ndarray
    first_lead: str
    second: np.ndarray
    second_lead: str
    treatment_first: bool = field(repr=False)

    def swapped(self) -> View:
        """The same view with its two nights presented in the other order.

        Credit is provably invariant to presentation order — the rule's score is antisymmetric and
        the correct answer moves with it — so this is the exact check for order leakage, and it is
        stronger than inspecting whether accuracy happens to differ between the two layouts.
        """
        return View(
            self.name,
            self.second,
            self.second_lead,
            self.first,
            self.first_lead,
            not self.treatment_first,
        )


def make_views(x_subject, rng, views=VIEWS) -> tuple[View, ...]:
    """Build the views for one subject's ``(2, 2, D)`` block, shuffling presentation per view.

    Order is drawn independently for each view from ``rng``, so a scorer that ignores the features
    and always answers "first" scores 0.5 in expectation rather than inheriting a fixed layout.
    """
    x = np.asarray(x_subject, dtype=np.float64)
    if x.ndim != 3 or x.shape[:2] != (2, 2):
        raise ValueError(f"expected one subject's (2, 2, D) block, got shape {x.shape}")
    out = []
    for name in views:
        placebo_lead, treatment_lead = name[0], name[1]
        placebo = x[0, LEAD_INDEX[placebo_lead]]
        treatment = x[1, LEAD_INDEX[treatment_lead]]
        treatment_first = bool(rng.integers(2))
        if treatment_first:
            out.append(View(name, treatment, treatment_lead, placebo, placebo_lead, True))
        else:
            out.append(View(name, placebo, placebo_lead, treatment, treatment_lead, False))
    return tuple(out)


@dataclass(frozen=True)
class PairScore:
    """``signed`` > 0 picks the first night, < 0 the second, and a tie yields ``choice='tie'``."""

    signed: float
    choice: str
    reason: str | None = None


def score_pair(
    first,
    first_lead: str,
    second,
    second_lead: str,
    treatment_direction,
    lead_shift=None,
    tol: float = TIE_TOL,
) -> PairScore:
    """Pick the night whose vector projects further along ``treatment_direction``.

    This is both rules in the design document. With ``lead_shift=None`` it is the raw rule. Given a
    lead shift it is the corrected rule, which first subtracts ``l * lead_shift`` from each night,
    where ``l`` is that night's lead index — so F, the reference lead, is left alone and the
    subtraction cancels exactly on a same-lead view.

    The score is ``M . (first - second)`` and is therefore antisymmetric in its two nights: swapping
    the inputs reverses the sign. A zero treatment direction, or a difference orthogonal to it,
    gives a tie with a reason rather than an arbitrary pick.
    """
    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    m = np.asarray(treatment_direction, dtype=np.float64)
    if not (a.shape == b.shape == m.shape) or a.ndim != 1:
        raise ValueError(f"expected matching 1-D vectors, got {a.shape}, {b.shape}, {m.shape}")
    for lead in (first_lead, second_lead):
        if lead not in LEAD_INDEX:
            raise ValueError(f"unknown lead code {lead!r}")

    if lead_shift is not None:
        shift = np.asarray(lead_shift, dtype=np.float64)
        if shift.shape != a.shape:
            raise ValueError(f"lead shift shape {shift.shape} != night shape {a.shape}")
        a = a - LEAD_INDEX[first_lead] * shift
        b = b - LEAD_INDEX[second_lead] * shift

    if norm(m) <= ZERO_TOL:
        return PairScore(0.0, "tie", "no treatment direction: M has zero norm")
    signed = float(np.dot(m, a - b))
    if abs(signed) <= tol:
        return PairScore(signed, "tie", "scores tie within numerical tolerance")
    return PairScore(signed, "first" if signed > 0 else "second")


def credit(score: PairScore, treatment_first: bool) -> float:
    """1.0 for the treatment night, 0.0 for the placebo night, 0.5 for a tie."""
    if score.choice == "tie":
        return 0.5
    return float((score.choice == "first") == treatment_first)


def score_views(views, treatment_direction, lead_shift=None, tol: float = TIE_TOL) -> list[dict]:
    """Score every view of one subject and award credit. One row per view."""
    rows = []
    for v in views:
        s = score_pair(
            v.first,
            v.first_lead,
            v.second,
            v.second_lead,
            treatment_direction,
            lead_shift=lead_shift,
            tol=tol,
        )
        rows.append(
            {
                "view": v.name,
                "kind": VIEW_KIND[v.name],
                "rule": "raw" if lead_shift is None else "corrected",
                "first_lead": v.first_lead,
                "second_lead": v.second_lead,
                # Retained for the order-leakage check: credit must not depend on this.
                "treatment_first": v.treatment_first,
                "signed": s.signed,
                "choice": s.choice,
                "credit": credit(s, v.treatment_first),
                "reason": s.reason,
            }
        )
    return rows


def run_loso(
    pairs,
    seed: int,
    *,
    standardize: bool = True,
    rules: tuple[str, ...] = ("raw", "corrected"),
    tol: float = TIE_TOL,
) -> tuple[list[dict], list[dict]]:
    """Out-of-fold blinded evaluation over a paired set. Returns ``(view rows, fold rows)``.

    Every fitted quantity — the standardizer, the lead shift and the treatment direction — comes
    from the fold's training subjects alone, and the excluded subject's labels are used only to
    award credit after the scorer has answered.

    Both rules score the *same* views, with the same presentation order, so the corrected-minus-raw
    gain is a paired comparison on identical inputs. Presentation order is drawn once per subject
    from ``seed``, which the caller records.

    Fold rows carry the per-subject alignment diagnostics ``cos(d_i, D)`` and ``cos(m_i, M)``. The
    interaction ``h_i`` is deliberately absent: it is exactly identified for a single subject and is
    only interpretable as an across-subject spread, which the caller computes from
    :func:`leadshift.contrasts.subject_contrasts`.
    """
    unknown = [r for r in rules if r not in ("raw", "corrected")]
    if unknown:
        raise ValueError(f"unknown scoring rules {unknown}")
    rng = np.random.default_rng(seed)
    view_rows: list[dict] = []
    fold_rows: list[dict] = []

    for fold in contrasts.loso_folds(pairs.subjects):
        train = pairs.select(fold.train)
        held_out = pairs.subject(fold.test)
        n_dropped = 0
        if standardize:
            std = contrasts.fit_standardizer(train.observations())
            train_x, held_out = std.apply(train.x), std.apply(held_out)
            n_dropped = std.n_dropped
        else:
            train_x = train.x
        lead_shift, treatment_direction = contrasts.fit_shifts(train_x)

        own = contrasts.subject_contrasts(held_out[None, ...])
        cos_d, reason_d = contrasts.cosine(own.d[0], lead_shift)
        cos_m, reason_m = contrasts.cosine(own.m[0], treatment_direction)
        fold_rows.append(
            {
                "subject_id": fold.test,
                "n_train": len(fold.train),
                "n_dropped_coords": n_dropped,
                "cos_subject_lead_shift": cos_d,
                "cos_subject_lead_shift_reason": reason_d,
                "cos_subject_treatment_shift": cos_m,
                "cos_subject_treatment_shift_reason": reason_m,
                **contrasts.geometry(lead_shift, treatment_direction),
            }
        )

        # One draw of presentation order per subject, shared by every rule.
        if not rules:
            continue
        views = make_views(held_out, rng)
        for rule in rules:
            shift = lead_shift if rule == "corrected" else None
            view_rows += [
                {"subject_id": fold.test, **r}
                for r in score_views(views, treatment_direction, shift, tol=tol)
            ]
    return view_rows, fold_rows
