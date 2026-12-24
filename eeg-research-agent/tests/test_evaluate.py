"""View construction, the raw and corrected scoring rules, ties and credit."""

from __future__ import annotations

import numpy as np
import pytest

from leadshift import contrasts, evaluate
from tests import synthetic

ATOL = 1e-6


def _cohort(**kw):
    return synthetic.generate(n_subjects=8, n_dims=16, **kw)


def _rng(seed: int = 41):
    return np.random.default_rng(seed)


# --- views -----------------------------------------------------------------


def test_views_pair_the_right_cells_and_report_the_right_leads():
    s = _cohort()
    block = s.pairs.subject("S-00")
    views = {v.name: v for v in evaluate.make_views(block, _rng())}
    assert set(views) == set(evaluate.VIEWS)
    for name, v in views.items():
        placebo_lead, treatment_lead = name[0], name[1]
        expected = {
            treatment_lead: block[1, contrasts.LEAD_INDEX[treatment_lead]],
            placebo_lead: block[0, contrasts.LEAD_INDEX[placebo_lead]],
        }
        if v.treatment_first:
            assert (v.first_lead, v.second_lead) == (treatment_lead, placebo_lead)
        else:
            assert (v.first_lead, v.second_lead) == (placebo_lead, treatment_lead)
        # Same-lead views name one lead twice, so compare by position instead.
        if placebo_lead != treatment_lead:
            assert np.array_equal(v.first, expected[v.first_lead])
            assert np.array_equal(v.second, expected[v.second_lead])


def test_view_order_is_reproducible_and_actually_varies():
    block = _cohort().pairs.subject("S-00")
    first = [v.treatment_first for v in evaluate.make_views(block, _rng())]
    assert first == [v.treatment_first for v in evaluate.make_views(block, _rng())]
    draws = [
        v.treatment_first for seed in range(50) for v in evaluate.make_views(block, _rng(seed))
    ]
    assert set(draws) == {True, False}


def test_views_reject_a_wrongly_shaped_block():
    with pytest.raises(ValueError, match=r"\(2, 2, D\)"):
        evaluate.make_views(np.zeros((2, 3, 16)), _rng())


# --- the scoring rule -------------------------------------------------------


def test_swapping_the_two_nights_reverses_the_signed_score():
    rng = _rng()
    a, b, m = rng.standard_normal((3, 16))
    forward = evaluate.score_pair(a, "F", b, "P", m)
    backward = evaluate.score_pair(b, "P", a, "F", m)
    assert forward.signed == pytest.approx(-backward.signed, abs=ATOL)
    assert {forward.choice, backward.choice} == {"first", "second"}


def test_the_correction_cancels_exactly_on_a_same_lead_view():
    rng = _rng()
    a, b, m, shift = rng.standard_normal((4, 16))
    for lead in ("F", "P"):
        raw = evaluate.score_pair(a, lead, b, lead, m)
        corrected = evaluate.score_pair(a, lead, b, lead, m, lead_shift=shift)
        assert corrected.signed == pytest.approx(raw.signed, abs=ATOL)
        assert corrected.choice == raw.choice


def test_a_zero_treatment_direction_ties_with_a_reason():
    score = evaluate.score_pair(np.ones(4), "F", np.zeros(4), "P", np.zeros(4))
    assert score.choice == "tie"
    assert "zero norm" in score.reason
    assert evaluate.credit(score, treatment_first=True) == 0.5


def test_identical_corrected_nights_tie():
    """Zero treatment effect and no noise: the corrected pair cancels and must not guess."""
    s = _cohort(a=0.0)
    lead, treatment = contrasts.fit_shifts(s.pairs.x)
    rows = []
    for subject in s.pairs.subjects:
        views = evaluate.make_views(s.pairs.subject(subject), _rng())
        rows += evaluate.score_views(views, s.lead_shift, lead_shift=lead)
    assert {r["choice"] for r in rows} == {"tie"}
    assert {r["credit"] for r in rows} == {0.5}
    # The fitted direction is itself zero here, which is reported rather than scored.
    assert contrasts.norm(treatment) == pytest.approx(0.0, abs=ATOL)


def test_score_pair_rejects_bad_inputs():
    with pytest.raises(ValueError, match="unknown lead"):
        evaluate.score_pair(np.ones(4), "F", np.ones(4), "Q", np.ones(4))
    with pytest.raises(ValueError, match="matching 1-D"):
        evaluate.score_pair(np.ones(4), "F", np.ones(3), "P", np.ones(4))
    with pytest.raises(ValueError, match="lead shift shape"):
        evaluate.score_pair(np.ones(4), "F", np.ones(4), "P", np.ones(4), lead_shift=np.ones(3))


# --- end to end on the noise-free cohort -------------------------------------


def _run(s, rule: str, seed: int = 41, standardize: bool = False):
    """Out-of-fold rows for one rule, through the production runner rather than a copy of it."""
    view_rows, _ = evaluate.run_loso(s.pairs, seed, standardize=standardize, rules=(rule,))
    return view_rows


def test_the_corrected_rule_is_exact_on_a_noise_free_cohort():
    rows = _run(_cohort(), "corrected")
    assert len(rows) == 8 * 4
    assert {r["credit"] for r in rows} == {1.0}


def test_standardizing_each_fold_does_not_change_the_noise_free_answer():
    rows = _run(_cohort(), "corrected", standardize=True)
    assert {r["credit"] for r in rows} == {1.0}


def test_credit_is_exactly_invariant_to_presentation_order():
    """Order leakage, checked as an identity rather than by comparing two noisy accuracies.

    The signed score is antisymmetric and the correct answer swaps with the nights, so reversing a
    view must leave its credit untouched for every view of every subject.
    """
    s = _cohort(a=0.3, cos_uv=0.4, night_sd=0.5, lead_sd=0.5, seed=5)
    rng = _rng()
    seen_orders = set()
    for fold in contrasts.loso_folds(s.pairs.subjects):
        lead, treatment = contrasts.fit_shifts(s.pairs.select(fold.train).x)
        for view in evaluate.make_views(s.pairs.subject(fold.test), rng):
            seen_orders.add(view.treatment_first)
            forward = evaluate.score_views([view], treatment, lead)[0]
            reverse = evaluate.score_views([view.swapped()], treatment, lead)[0]
            assert forward["credit"] == reverse["credit"]
            assert forward["signed"] == pytest.approx(-reverse["signed"], abs=ATOL)
    assert seen_orders == {True, False}


def test_the_correction_rescues_a_switched_view_the_raw_rule_gets_wrong():
    """With the lead shift parallel to the treatment shift and twice its size, the raw rule is
    misled on one switch direction and the corrected rule is not. This is why the rule exists."""
    s = _cohort(cos_uv=1.0)
    raw = {r["view"]: r["credit"] for r in _run(s, "raw") if r["subject_id"] == "S-00"}
    corrected = {r["view"]: r["credit"] for r in _run(s, "corrected") if r["subject_id"] == "S-00"}
    assert raw["PF"] == 0.0
    assert corrected["PF"] == 1.0
    assert all(c == 1.0 for c in corrected.values())


def test_both_rules_score_the_same_views_in_the_same_order():
    """The corrected-minus-raw gain is only paired if the two rules saw identical presentations."""
    view_rows, _ = evaluate.run_loso(_cohort(night_sd=0.3, lead_sd=0.3, seed=2).pairs, 41)
    raw = [r for r in view_rows if r["rule"] == "raw"]
    corrected = [r for r in view_rows if r["rule"] == "corrected"]
    keys = ("subject_id", "view", "first_lead", "second_lead", "treatment_first")
    assert [tuple(r[k] for k in keys) for r in raw] == [
        tuple(r[k] for k in keys) for r in corrected
    ]


def test_fold_rows_report_per_subject_alignment_and_no_interaction_term():
    s = _cohort(night_sd=0.3, lead_sd=0.3, seed=3)
    _, fold_rows = evaluate.run_loso(s.pairs, 41)
    assert [r["subject_id"] for r in fold_rows] == sorted(s.pairs.subjects)
    assert all(r["n_train"] == len(s.pairs.subjects) - 1 for r in fold_rows)
    assert all(-1.0 <= r["cos_subject_lead_shift"] <= 1.0 for r in fold_rows)
    # h_i is exactly identified per subject and must not be exposed as one.
    assert not [k for k in fold_rows[0] if "interaction" in k or k.endswith("_h")]


def test_run_loso_rejects_an_unknown_rule():
    with pytest.raises(ValueError, match="unknown scoring rules"):
        evaluate.run_loso(_cohort().pairs, 41, rules=("magic",))


def test_loso_fits_without_the_held_out_subject(monkeypatch):
    """A change to subject zero must leave its fold's fitted parameters unchanged."""
    pairs = _cohort(night_sd=0.3, lead_sd=0.2).pairs
    first = pairs.subjects.index(min(pairs.subjects))
    altered = pairs.x.copy()
    altered[first, 1, 1] += 1000
    scales, shifts = [], []
    standardize, fit = contrasts.fit_standardizer, contrasts.fit_shifts

    def record_scale(x):
        std = standardize(x)
        scales.append((std.mean, std.scale))
        return std

    def record_shifts(x):
        shifts.append(fit(x))
        return shifts[-1]

    monkeypatch.setattr(contrasts, "fit_standardizer", record_scale)
    monkeypatch.setattr(contrasts, "fit_shifts", record_shifts)
    for cohort in (pairs, contrasts.PairedSet(pairs.subjects, altered)):
        evaluate.run_loso(cohort, 41)
    for params in (scales, shifts):
        np.testing.assert_array_equal(params[0], params[len(pairs.subjects)])


def test_null_cohorts_score_near_chance():
    """Measure uncertainty across independent cohorts, keeping all views together."""
    results = []
    for seed in range(41, 141):
        pairs = synthetic.generate(a=0, night_sd=0.5, lead_sd=0.5, seed=seed).pairs
        views, _ = evaluate.run_loso(pairs, seed)
        corrected = [v for v in views if v["rule"] == "corrected"]

        def mean(rows):
            return np.mean([v["credit"] for v in rows])

        results.append(
            [
                mean(corrected),
                mean(v for v in views if v["rule"] == "raw"),
                mean(v for v in corrected if v["kind"] == "same"),
                mean(v for v in corrected if v["kind"] == "switched"),
                mean(v for v in corrected if v["treatment_first"])
                - mean(v for v in corrected if not v["treatment_first"]),
            ]
        )
    scores = np.asarray(results)
    tolerance = np.maximum(0.005, 3 * scores.std(axis=0, ddof=1) / np.sqrt(len(scores)))
    assert np.all(abs(scores.mean(axis=0) - [0.5, 0.5, 0.5, 0.5, 0]) <= tolerance)


def test_zero_effect_corrected_views_all_tie():
    views, _ = evaluate.run_loso(_cohort(a=0).pairs, 41, rules=("corrected",))
    assert views and all(v["choice"] == "tie" and v["credit"] == 0.5 for v in views)
