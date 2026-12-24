"""Pairing guards, fold-local fitting, contrast identities and shift geometry.

Deterministic identities are checked at absolute tolerance 1e-6 in float64, as 01 specifies.
"""

from __future__ import annotations

import numpy as np
import pytest

from leadshift import contrasts, synthetic

ATOL = 1e-6


def _synth(**kw):
    return synthetic.generate(n_subjects=8, n_dims=16, **kw)


# --- pairing ---------------------------------------------------------------


def test_paired_set_round_trips_through_long_form():
    pairs = _synth().pairs
    frame, vectors = synthetic.long_form(pairs)
    rebuilt = contrasts.paired_set(frame, vectors)
    assert rebuilt.subjects == pairs.subjects
    assert np.array_equal(rebuilt.x, pairs.x)
    assert rebuilt.exclusions == ()


def test_paired_set_is_insensitive_to_row_order():
    """Keys, not positions, place a vector in the grid."""
    pairs = _synth().pairs
    frame, vectors = synthetic.long_form(pairs)
    order = np.random.default_rng(0).permutation(len(frame))
    shuffled = contrasts.paired_set(frame.iloc[order].reset_index(drop=True), vectors[order])
    assert np.array_equal(shuffled.x, pairs.x)


def test_duplicate_keys_are_rejected():
    frame, vectors = synthetic.long_form(_synth().pairs)
    frame.loc[1, ["subject_id", "condition", "lead"]] = frame.loc[0, :].to_numpy()
    with pytest.raises(ValueError, match="duplicate"):
        contrasts.paired_set(frame, vectors)


def test_duplicate_keys_are_rejected_even_when_dropping_is_allowed():
    """Two vectors claiming one cell is ambiguity, not incompleteness: never silently resolved."""
    frame, vectors = synthetic.long_form(_synth().pairs)
    frame.loc[1, ["subject_id", "condition", "lead"]] = frame.loc[0, :].to_numpy()
    with pytest.raises(ValueError, match="duplicate"):
        contrasts.paired_set(frame, vectors, drop_incomplete=True)


def test_missing_lead_is_rejected_or_excluded_with_a_reason():
    pairs = _synth().pairs
    frame, vectors = synthetic.long_form(pairs)
    drop = frame.index[(frame.subject_id == "S-03") & (frame.lead == "P")][0]
    frame, vectors = frame.drop(index=drop), np.delete(vectors, drop, axis=0)

    with pytest.raises(ValueError, match="broken pairing"):
        contrasts.paired_set(frame, vectors)

    kept = contrasts.paired_set(frame, vectors, drop_incomplete=True)
    assert "S-03" not in kept.subjects
    assert kept.exclusions == (
        ("S-03", "incomplete grid: 3 of 4 (subject, condition, lead) cells"),
    )


def test_non_finite_vectors_are_rejected_or_excluded():
    frame, vectors = synthetic.long_form(_synth().pairs)
    vectors[5, 2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        contrasts.paired_set(frame, vectors)
    kept = contrasts.paired_set(frame, vectors, drop_incomplete=True)
    assert kept.exclusions == (("S-01", "non-finite vector"),)
    assert "S-01" not in kept.subjects


def test_unknown_labels_are_rejected():
    frame, vectors = synthetic.long_form(_synth().pairs)
    frame.loc[0, "condition"] = "PLACEBO"
    with pytest.raises(ValueError, match="unknown condition"):
        contrasts.paired_set(frame, vectors)


def test_mismatched_row_count_is_rejected():
    frame, vectors = synthetic.long_form(_synth().pairs)
    with pytest.raises(ValueError, match="key rows"):
        contrasts.paired_set(frame, vectors[:-1])


def test_select_rejects_an_unknown_subject():
    pairs = _synth().pairs
    with pytest.raises(KeyError, match="not in this paired set"):
        pairs.select(["S-00", "S-99"])
    assert pairs.select(["S-02", "S-00"]).subjects == ("S-00", "S-02")


# --- folds -----------------------------------------------------------------


def test_fold_rejects_its_own_held_out_subject_in_training():
    with pytest.raises(ValueError, match="also in the training set"):
        contrasts.Fold(("S-00", "S-01"), "S-01")


def test_loso_folds_cover_every_subject_exactly_once():
    subjects = [f"S-{i:02d}" for i in range(5)]
    folds = contrasts.loso_folds(subjects)
    assert [f.test for f in folds] == subjects
    for f in folds:
        assert set(f.train) == set(subjects) - {f.test}


# --- standardization -------------------------------------------------------


def test_standardizer_centres_scales_and_drops_constant_coordinates():
    obs = np.array([[1.0, 5.0, 2.0], [3.0, 5.0, 4.0], [5.0, 5.0, 12.0]])
    std = contrasts.fit_standardizer(obs)
    assert std.keep.tolist() == [True, False, True]
    assert std.n_dropped == 1
    out = std.apply(obs)
    assert out.shape == (3, 2)
    assert np.allclose(out.mean(axis=0), 0.0, atol=ATOL)
    assert np.allclose(out.std(axis=0), 1.0, atol=ATOL)


def test_standardizer_applies_to_a_held_out_row_with_training_parameters():
    obs = np.array([[0.0, 0.0], [2.0, 4.0]])
    std = contrasts.fit_standardizer(obs)
    assert np.allclose(std.apply(np.array([1.0, 2.0])), [0.0, 0.0], atol=ATOL)


def test_fitted_parameters_do_not_depend_on_held_out_values():
    """The central leakage guard: a held-out subject must be invisible to every fit."""
    pairs = _synth(night_sd=0.3, lead_sd=0.2, seed=7).pairs
    fold = contrasts.loso_folds(pairs.subjects)[3]
    train = pairs.select(fold.train)
    std = contrasts.fit_standardizer(train.observations())
    shifts = contrasts.fit_shifts(train.x)

    tampered = pairs.x.copy()
    tampered[pairs.subjects.index(fold.test)] += 1e3
    t_train = contrasts.PairedSet(pairs.subjects, tampered).select(fold.train)
    t_std = contrasts.fit_standardizer(t_train.observations())
    t_shifts = contrasts.fit_shifts(t_train.x)

    assert np.array_equal(std.mean, t_std.mean)
    assert np.array_equal(std.scale, t_std.scale)
    assert all(np.array_equal(p, q) for p, q in zip(shifts, t_shifts, strict=True))


# --- contrast identities ---------------------------------------------------


def test_orthogonal_effects_are_recovered_exactly():
    s = _synth()
    c = contrasts.subject_contrasts(s.pairs.x)
    assert np.allclose(c.d, s.lead_shift, atol=ATOL)
    assert np.allclose(c.m, s.treatment_shift, atol=ATOL)
    lead, treatment = contrasts.fit_shifts(s.pairs.x)
    assert np.allclose(lead, s.lead_shift, atol=ATOL)
    assert np.allclose(treatment, s.treatment_shift, atol=ATOL)


def test_subtracting_the_signed_lead_shift_restores_the_treatment_contrast():
    """The cross-lead contrast carries both shifts; removing the signed lead shift leaves a u."""
    s = _synth()
    lead, _ = contrasts.fit_shifts(s.pairs.x)
    cross = s.pairs.x[:, 1, 1, :] - s.pairs.x[:, 0, 0, :]  # treatment on P vs placebo on F
    assert np.allclose(cross - lead, s.treatment_shift, atol=ATOL)


def test_interaction_is_zero_when_the_model_is_additive():
    c = contrasts.subject_contrasts(_synth().pairs.x)
    assert np.allclose(c.h, 0.0, atol=ATOL)
    assert contrasts.spread(c.h) == pytest.approx(0.0, abs=ATOL)


def test_contrasts_reject_a_wrongly_shaped_block():
    with pytest.raises(ValueError, match=r"\(n, 2, 2, D\)"):
        contrasts.subject_contrasts(np.zeros((4, 2, 3, 16)))


# --- geometry ---------------------------------------------------------------


def test_projection_orthogonal_to_the_lead_direction_retains_the_expected_fraction():
    s = _synth(cos_uv=0.8)
    _, treatment = contrasts.fit_shifts(s.pairs.x)
    residual, reason = contrasts.project_out(treatment, s.v)
    assert reason is None
    assert contrasts.norm(residual) == pytest.approx(0.6 * s.a, abs=ATOL)
    # The alternative correction keeps the whole effect: subtracting a known signed offset.
    lead, _ = contrasts.fit_shifts(s.pairs.x)
    cross = s.pairs.x[:, 1, 1, :] - s.pairs.x[:, 0, 0, :]
    assert np.allclose(contrasts.norm((cross - lead)[0]), s.a, atol=ATOL)


def test_parallel_effects_are_erased_by_the_projection():
    """The deliberate failure case: with cos(u, v) = 1 the projection removes the effect itself."""
    s = _synth(cos_uv=1.0)
    _, treatment = contrasts.fit_shifts(s.pairs.x)
    residual, _ = contrasts.project_out(treatment, s.v)
    assert contrasts.norm(residual) == pytest.approx(0.0, abs=ATOL)


def test_cosine_is_missing_with_a_reason_for_a_zero_vector():
    value, reason = contrasts.cosine(np.zeros(4), np.ones(4))
    assert np.isnan(value)
    assert "zero norm" in reason
    value, reason = contrasts.cosine(np.ones(4), np.ones(4))
    assert value == pytest.approx(1.0, abs=ATOL)
    assert reason is None


def test_projection_reports_a_zero_direction_instead_of_silently_doing_nothing():
    x = np.arange(4, dtype=float)
    out, reason = contrasts.project_out(x, np.zeros(4))
    assert np.array_equal(out, x)
    assert "zero norm" in reason


def test_geometry_reports_the_planted_ratio_and_cosine():
    s = _synth()
    lead, treatment = contrasts.fit_shifts(s.pairs.x)
    g = contrasts.geometry(lead, treatment)
    assert g["norm_lead_shift"] == pytest.approx(s.c, abs=ATOL)
    assert g["norm_treatment_shift"] == pytest.approx(s.a, abs=ATOL)
    assert g["norm_ratio"] == pytest.approx(s.c / s.a, abs=ATOL)
    assert g["cos_lead_treatment"] == pytest.approx(0.0, abs=ATOL)
    assert g["reason"] is None


def test_geometry_of_a_zero_treatment_shift_is_missing_not_zero():
    s = _synth(a=0.0)
    lead, treatment = contrasts.fit_shifts(s.pairs.x)
    g = contrasts.geometry(lead, treatment)
    assert np.isnan(g["cos_lead_treatment"]) and np.isnan(g["norm_ratio"])
    assert "zero norm" in g["reason"]


def test_spread_matches_the_summed_coordinate_variance():
    v = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]])
    assert contrasts.spread(v) == pytest.approx(np.sqrt(0.5 + 2.0), abs=ATOL)


# --- the sign-flip noise floor ----------------------------------------------


def test_sign_flip_null_recovers_a_known_noise_floor():
    """With no real shift, the null must sit where the observed statistic sits.

    16 subjects of pure noise give a mean whose norm is positive by construction. The null is
    centred on that value, so an observed norm drawn from the same noise is unremarkable against it.
    """
    rng = np.random.default_rng(0)
    pure_noise = rng.standard_normal((16, 200))
    observed = contrasts.norm(pure_noise.mean(axis=0))
    null = contrasts.sign_flip_null(pure_noise, np.random.default_rng(1), 2000)
    assert null.shape == (2000,)
    assert 0.2 < float((null >= observed).mean()) < 0.8


def test_sign_flip_null_is_cleared_by_a_real_shift():
    rng = np.random.default_rng(0)
    planted = rng.standard_normal((16, 200)) + 2.0  # a shift far above the noise floor
    observed = contrasts.norm(planted.mean(axis=0))
    null = contrasts.sign_flip_null(planted, np.random.default_rng(1), 2000)
    assert float((null >= observed).mean()) == 0.0


def test_sign_flip_null_does_not_depend_on_the_signs_it_was_handed():
    """A subject's contrast and its negation describe the same paired magnitude, so the null is the
    same distribution either way. It is a distributional claim, not a per-draw identity: with the
    same seed the individual draws differ, only their law is shared."""
    rng = np.random.default_rng(2)
    c = rng.standard_normal((16, 32))
    flipped = c.copy()
    flipped[3] *= -1
    a = contrasts.sign_flip_null(c, np.random.default_rng(5), 20000)
    b = contrasts.sign_flip_null(flipped, np.random.default_rng(6), 20000)
    assert np.median(a) == pytest.approx(np.median(b), rel=0.03)
    assert np.quantile(a, 0.975) == pytest.approx(np.quantile(b, 0.975), rel=0.03)
