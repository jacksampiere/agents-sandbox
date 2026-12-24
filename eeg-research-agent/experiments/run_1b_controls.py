"""1B | Deterministic numerical controls for the contrast arithmetic and the blinded scorer.

Run from the project root, in this project's own environment (no torch, no recordings):

    uv run python experiments/run_1b_controls.py

Everything here is synthetic. No EDF is opened, no feature store is read and no subject — reserved
or discovery — is touched, so this script cannot see an outcome. Its only claim is that the
arithmetic in ``contrasts.py`` and ``evaluate.py`` recovers planted quantities, reports undefined
ones as missing, and rejects broken input. Synthetic success validates arithmetic only.

The script writes one row per control to ``results/<run-id>/controls.parquet`` with the expected and
observed values side by side, and exits non-zero if any deterministic identity failed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leadshift import contrasts, evaluate, runio, synthetic

# --- config (edit here) ---
N_SUBJECTS = 64
N_DIMS = 16
SEED = 41
A = 1.0  # treatment shift size
C = 2.0  # lead shift size; C/A = 2 encodes a guess, not a measurement (see 01)
COS_08 = 0.8
NULL_SEEDS = 100  # seeds for the zero-treatment null
NULL_NOISE_SD = 0.5  # per coordinate, applied to both night and lead noise
ATOL = 1e-6  # deterministic identities, float64
NULL_SIGMA = 3.0  # null bands are this many standard errors of the across-seed mean
NULL_BAND_FLOOR = 0.005  # floor, so a degenerate spread cannot produce an unfalsifiable band

rows: list[dict] = []


def identity(check: str, quantity: str, observed, expected, note: str = "", tol: float = ATOL):
    """Record a deterministic identity: observed must equal expected to ``tol``."""
    obs, exp = float(observed), float(expected)
    diff = abs(obs - exp)
    rows.append(
        {
            "check": check,
            "quantity": quantity,
            "kind": "identity",
            "expected": f"{exp:.6g}",
            "observed": f"{obs:.6g}",
            "abs_diff": diff,
            "tol": tol,
            "passed": bool(diff <= tol),
            "note": note,
        }
    )


def band(check: str, quantity: str, observed, expected, width: float, note: str = ""):
    """Record a stochastic check: inspected against a descriptive band, not an identity."""
    obs, exp = float(observed), float(expected)
    diff = abs(obs - exp)
    rows.append(
        {
            "check": check,
            "quantity": quantity,
            "kind": "stochastic",
            "expected": f"{exp:.6g} +/- {width:g}",
            "observed": f"{obs:.6g}",
            "abs_diff": diff,
            "tol": width,
            "passed": bool(diff <= width),
            "note": note,
        }
    )


def report(check: str, quantity: str, observed: str, expected: str, passed: bool, note: str = ""):
    """Record a non-numeric control: a rejection, a reason string, a logged exclusion."""
    rows.append(
        {
            "check": check,
            "quantity": quantity,
            "kind": "rejection",
            "expected": expected,
            "observed": observed,
            "abs_diff": None,
            "tol": None,
            "passed": bool(passed),
            "note": note,
        }
    )


def rejects(check: str, quantity: str, call, note: str = "") -> None:
    """Record that a malformed input is refused explicitly rather than silently averaged over."""
    try:
        call()
    except (ValueError, KeyError, AssertionError) as exc:
        text = str(exc).split("\n")[0]
        report(
            check, quantity, f"{type(exc).__name__}: {text[:90]}", "explicit rejection", True, note
        )
    else:
        report(check, quantity, "no exception", "explicit rejection", False, note)


def cohort(**kw):
    """One synthetic cohort at this script's config; keyword arguments override a case at a time."""
    settings = {"n_subjects": N_SUBJECTS, "n_dims": N_DIMS, "a": A, "c": C, "seed": SEED, **kw}
    return synthetic.generate(**settings)


def accuracy(view_rows, rule: str, **where) -> float:
    sel = [r for r in view_rows if r["rule"] == rule and all(r[k] == v for k, v in where.items())]
    return float(np.mean([r["credit"] for r in sel])) if sel else float("nan")


def main() -> None:
    run_id = runio.new_run_id("1b-controls")
    out = runio.run_dir(run_id)
    print(f"run {run_id}\n  results -> {out}\n  synthetic only: no recording, no feature store\n")

    with runio.Timer() as total_timer:
        # --- 1. orthogonal effects, noise free ---------------------------------
        s = cohort(cos_uv=0.0)
        c = contrasts.subject_contrasts(s.pairs.x)
        lead, treatment = contrasts.fit_shifts(s.pairs.x)
        check = "orthogonal effects"
        identity(
            check, "max |D - c v|", np.abs(lead - s.lead_shift).max(), 0.0, "paired lead shift"
        )
        identity(
            check,
            "max |M - a u|",
            np.abs(treatment - s.treatment_shift).max(),
            0.0,
            "paired treatment shift",
        )
        cross = s.pairs.x[:, 1, 1, :] - s.pairs.x[:, 0, 0, :]
        identity(
            check,
            "max |(x(1,P) - x(0,F) - D) - a u|",
            np.abs(cross - lead - s.treatment_shift).max(),
            0.0,
            "subtracting the signed lead shift restores the treatment contrast",
        )
        identity(check, "spread(h_i)", contrasts.spread(c.h), 0.0, "additive model, no interaction")
        g = contrasts.geometry(lead, treatment)
        identity(check, "||D|| / ||M||", g["norm_ratio"], C / A, "planted ratio")
        identity(check, "cos(D, M)", g["cos_lead_treatment"], 0.0, "planted orthogonality")

        view_rows, fold_rows = evaluate.run_loso(s.pairs, SEED)
        identity(
            check,
            "corrected accuracy, all views",
            accuracy(view_rows, "corrected"),
            1.0,
            "out of fold, fold-local standardization",
        )
        identity(
            check,
            "mean cos(m_i, M) out of fold",
            float(np.mean([r["cos_subject_treatment_shift"] for r in fold_rows])),
            1.0,
            "every subject carries the same planted treatment direction",
        )

        # --- 2. cosine 0.8 ------------------------------------------------------
        s08 = cohort(cos_uv=COS_08)
        lead08, treatment08 = contrasts.fit_shifts(s08.pairs.x)
        residual, reason = contrasts.project_out(treatment08, s08.v)
        check = f"cos(u, v) = {COS_08}"
        identity(
            check,
            "||P_perp M|| / ||M||",
            contrasts.norm(residual) / contrasts.norm(treatment08),
            np.sqrt(1 - COS_08**2),
            "projecting out the lead direction costs part of the effect",
        )
        report(check, "projection reason", str(reason), "None", reason is None)
        cross08 = s08.pairs.x[:, 1, 1, :] - s08.pairs.x[:, 0, 0, :]
        identity(
            check,
            "||x(1,P) - x(0,F) - D||",
            contrasts.norm((cross08 - lead08)[0]),
            A,
            "subtracting a known signed offset preserves the full effect",
        )

        # --- 3. parallel effects: the deliberate failure case --------------------
        s1 = cohort(cos_uv=1.0)
        lead1, treatment1 = contrasts.fit_shifts(s1.pairs.x)
        residual1, _ = contrasts.project_out(treatment1, s1.v)
        check = "parallel effects"
        identity(
            check,
            "||P_perp M||",
            contrasts.norm(residual1),
            0.0,
            "FAILURE CASE: projecting out the lead direction erases the effect itself",
        )
        identity(
            check, "cos(D, M)", contrasts.geometry(lead1, treatment1)["cos_lead_treatment"], 1.0
        )
        par_rows, _ = evaluate.run_loso(s1.pairs, SEED)
        identity(
            check,
            "raw accuracy, PF views",
            accuracy(par_rows, "raw", view="PF"),
            0.0,
            "FAILURE CASE: with C > A and parallel shifts the raw rule is misled on one direction",
        )
        identity(
            check,
            "corrected accuracy, PF views",
            accuracy(par_rows, "corrected", view="PF"),
            1.0,
            "the signed subtraction still recovers it; the projection does not",
        )

        # --- 4. zero treatment, no noise ----------------------------------------
        s0 = cohort(a=0.0, cos_uv=0.0)
        lead0, treatment0 = contrasts.fit_shifts(s0.pairs.x)
        g0 = contrasts.geometry(lead0, treatment0)
        check = "zero treatment, no noise"
        identity(check, "||M||", contrasts.norm(treatment0), 0.0, "nothing to find")
        report(
            check,
            "cos(D, M)",
            "nan: " + str(g0["reason"]),
            "missing, with a reason",
            bool(np.isnan(g0["cos_lead_treatment"]) and g0["reason"]),
            "an undefined cosine is reported as missing, never as 0.0",
        )
        null_rows, _ = evaluate.run_loso(s0.pairs, SEED)
        identity(
            check,
            "corrected tie rate",
            np.mean([r["choice"] == "tie" for r in null_rows if r["rule"] == "corrected"]),
            1.0,
            "corrected identical pairs tie rather than guess",
        )
        identity(check, "corrected accuracy", accuracy(null_rows, "corrected"), 0.5, "half credit")

        # --- 5. zero treatment, noisy nights -------------------------------------
        check = f"zero treatment, noise SD {NULL_NOISE_SD}"
        per_seed: list[dict] = []
        for k in range(NULL_SEEDS):
            sk = synthetic.generate(
                n_subjects=N_SUBJECTS,
                n_dims=N_DIMS,
                a=0.0,
                c=C,
                cos_uv=0.0,
                night_sd=NULL_NOISE_SD,
                lead_sd=NULL_NOISE_SD,
                seed=SEED + k,
            )
            vr, _ = evaluate.run_loso(sk.pairs, SEED + k)
            per_seed.append(
                {
                    "seed": SEED + k,
                    "corrected": accuracy(vr, "corrected"),
                    "raw": accuracy(vr, "raw"),
                    "corrected_same": accuracy(vr, "corrected", kind="same"),
                    "corrected_switched": accuracy(vr, "corrected", kind="switched"),
                    "corrected_treatment_first": accuracy(vr, "corrected", treatment_first=True),
                    "corrected_treatment_second": accuracy(vr, "corrected", treatment_first=False),
                }
            )
        null = pd.DataFrame(per_seed)
        null["order_difference"] = (
            null["corrected_treatment_first"] - null["corrected_treatment_second"]
        )
        null.to_parquet(out / "null_seeds.parquet", index=False)

        def null_band(column: str, expected: float, quantity: str, note: str) -> None:
            """Band each null quantity by its own across-seed spread rather than a fixed number.

            Views of one subject are strongly correlated, so a seed's accuracy is far noisier than
            its view count suggests. A hardcoded band would either raise false alarms or hide a real
            one; the observed spread across seeds is the honest scale.
            """
            sd = float(null[column].std(ddof=1))
            se = sd / np.sqrt(len(null))
            band(
                check,
                quantity,
                null[column].mean(),
                expected,
                max(NULL_SIGMA * se, NULL_BAND_FLOOR),
                f"{note} (across-seed SD {sd:.3f}, SE {se:.4f}, band = {NULL_SIGMA:g} SE)",
            )

        elevated = "no treatment effect exists; a systematically elevated score means leakage"
        for column in ("corrected", "raw", "corrected_same", "corrected_switched"):
            null_band(column, 0.5, f"mean {column} accuracy over {NULL_SEEDS} seeds", elevated)
        null_band(
            "order_difference",
            0.0,
            "accuracy(treatment first) - accuracy(treatment second)",
            "descriptive only: order invariance is proven as an identity below",
        )

        # --- 6. antisymmetry and the held-out guard -------------------------------
        check = "estimator guards"
        rng = np.random.default_rng(SEED)
        a_vec, b_vec, m_vec, shift = rng.standard_normal((4, N_DIMS))
        fwd = evaluate.score_pair(a_vec, "F", b_vec, "P", m_vec, lead_shift=shift)
        rev = evaluate.score_pair(b_vec, "P", a_vec, "F", m_vec, lead_shift=shift)
        identity(
            check,
            "|s(a,b) + s(b,a)|",
            abs(fwd.signed + rev.signed),
            0.0,
            "swapping the two nights reverses the signed score",
        )
        same_lead_raw = evaluate.score_pair(a_vec, "P", b_vec, "P", m_vec)
        same_lead_corrected = evaluate.score_pair(a_vec, "P", b_vec, "P", m_vec, lead_shift=shift)
        identity(
            check,
            "|s_corrected - s_raw| on a same-lead view",
            abs(same_lead_corrected.signed - same_lead_raw.signed),
            0.0,
            "the correction cancels exactly when both nights share a lead",
        )

        order_rng = np.random.default_rng(SEED)
        worst_order_change = 0.0
        s_mixed = cohort(a=0.3, cos_uv=0.4, night_sd=NULL_NOISE_SD, lead_sd=NULL_NOISE_SD)
        for order_fold in contrasts.loso_folds(s_mixed.pairs.subjects):
            fold_lead, fold_treat = contrasts.fit_shifts(s_mixed.pairs.select(order_fold.train).x)
            for view in evaluate.make_views(s_mixed.pairs.subject(order_fold.test), order_rng):
                forward = evaluate.score_views([view], fold_treat, fold_lead)[0]
                reverse = evaluate.score_views([view.swapped()], fold_treat, fold_lead)[0]
                worst_order_change = max(
                    worst_order_change, abs(forward["credit"] - reverse["credit"])
                )
        identity(
            check,
            "max |credit change| when presentation order is reversed",
            worst_order_change,
            0.0,
            "order leakage is impossible, not merely small: the score is antisymmetric and the "
            "correct answer swaps with the nights",
            tol=0.0,
        )

        noisy = cohort(night_sd=0.3, lead_sd=0.3)
        fold = contrasts.loso_folds(noisy.pairs.subjects)[0]
        train = noisy.pairs.select(fold.train)
        std, shifts = (
            contrasts.fit_standardizer(train.observations()),
            contrasts.fit_shifts(train.x),
        )
        tampered = noisy.pairs.x.copy()
        tampered[noisy.pairs.subjects.index(fold.test)] += 1e3
        t_train = contrasts.PairedSet(noisy.pairs.subjects, tampered).select(fold.train)
        t_std = contrasts.fit_standardizer(t_train.observations())
        t_shifts = contrasts.fit_shifts(t_train.x)
        identity(
            check,
            "max |param change| when held-out values are altered",
            max(
                np.abs(std.mean - t_std.mean).max(),
                np.abs(std.scale - t_std.scale).max(),
                np.abs(shifts[0] - t_shifts[0]).max(),
                np.abs(shifts[1] - t_shifts[1]).max(),
            ),
            0.0,
            "a held-out subject is invisible to every fitted parameter",
            tol=0.0,
        )

        # --- 7. broken pairing ------------------------------------------------------
        check = "broken pairing"
        frame, vectors = synthetic.long_form(cohort().pairs)

        dup = frame.copy()
        dup.loc[1, ["subject_id", "condition", "lead"]] = dup.loc[0, :].to_numpy()
        rejects(check, "duplicate keys", lambda: contrasts.paired_set(dup, vectors), "always fatal")
        rejects(
            check,
            "duplicate keys, drop_incomplete=True",
            lambda: contrasts.paired_set(dup, vectors, drop_incomplete=True),
            "ambiguity is never resolved silently",
        )

        drop = frame.index[(frame.subject_id == "S-03") & (frame.lead == "P")][0]
        short_frame = frame.drop(index=drop)
        short_vectors = np.delete(vectors, drop, axis=0)
        rejects(
            check,
            "missing lead",
            lambda: contrasts.paired_set(short_frame, short_vectors),
            "a partial subject cannot form a paired contrast",
        )
        kept = contrasts.paired_set(short_frame, short_vectors, drop_incomplete=True)
        report(
            check,
            "missing lead, drop_incomplete=True",
            f"{len(kept.subjects)} subjects kept, excluded {kept.exclusions}",
            f"{N_SUBJECTS - 1} subjects kept, 1 logged exclusion",
            len(kept.subjects) == N_SUBJECTS - 1 and len(kept.exclusions) == 1,
            "the exclusion is logged, not silent",
        )

        nan_vectors = vectors.copy()
        nan_vectors[5, 2] = np.nan
        rejects(
            check,
            "non-finite vector",
            lambda: contrasts.paired_set(frame, nan_vectors),
            "a non-finite coordinate would poison every mean it enters",
        )
        rejects(
            check,
            "held-out id in a fit call",
            lambda: contrasts.Fold(("S-00", "S-01"), "S-01"),
            "the central leakage guard",
        )
        rejects(
            check,
            "unknown subject in a fit selection",
            lambda: cohort().pairs.select(["S-00", "S-99"]),
            "a training set may not name a subject the store does not hold",
        )

    # --- write and report ----------------------------------------------------------
    table = pd.DataFrame(rows)
    table.to_parquet(out / "controls.parquet", index=False)

    width = max(len(r) for r in table["check"])
    for _, r in table.iterrows():
        flag = "PASS" if r["passed"] else "FAIL"
        detail = f"expected {r['expected']}, observed {r['observed']}"
        print(f"  {flag}  {r['check']:{width}s}  {r['quantity']}: {detail}")
        if r["note"]:
            print(f"        {r['note']}")

    identities = table[table["kind"] != "stochastic"]
    stochastic = table[table["kind"] == "stochastic"]
    all_identities_passed = bool(identities["passed"].all())
    all_bands_passed = bool(stochastic["passed"].all())

    runio.write_manifest(
        run_id,
        {
            "phase": "1B",
            "cohort": "synthetic",
            "inputs": "none: no recording, feature store or split is read",
            "generator": {
                "model": "x(i,t,l) = b_i + t a u + l c v + n_it + e_itl",
                "n_subjects": N_SUBJECTS,
                "n_dims": N_DIMS,
                "a": A,
                "c": C,
                "cos_uv_cases": [0.0, COS_08, 1.0],
                "null_noise_sd": NULL_NOISE_SD,
                "null_noise_applies_to": "both night noise n_it and lead noise e_itl",
                "dtype": "float64",
            },
            "seeds": {"generator": SEED, "presentation": SEED, "null_seeds": NULL_SEEDS},
            "tolerances": {
                "identity_atol": ATOL,
                "null_band_sigma": NULL_SIGMA,
                "null_band_floor": NULL_BAND_FLOOR,
                "tie_tol": evaluate.TIE_TOL,
            },
            "timing_s": {"total": round(total_timer.seconds, 1)},
            "tests": {
                "n_controls": len(table),
                "all_identities_passed": all_identities_passed,
                "all_bands_passed": all_bands_passed,
                "failed": sorted(
                    f"{r['check']} | {r['quantity']}" for _, r in table[~table["passed"]].iterrows()
                ),
            },
            "artifacts": {"controls": "controls.parquet", "null_seeds": "null_seeds.parquet"},
            "scope": "synthetic success validates arithmetic only",
        },
    )

    n_pass = int(table["passed"].sum())
    print(
        f"\n[done] {n_pass}/{len(table)} controls pass; {total_timer.seconds:.1f}s; manifest in {out}"
    )
    if not all_bands_passed:
        print(
            "\n[inspect] a null-accuracy band failed. The null has no treatment effect, so a "
            "systematically elevated score points at order leakage or a fitting path that sees "
            "the held-out subject. Do not proceed to the geometry gate before resolving it."
        )
    if not all_identities_passed:
        raise SystemExit("a deterministic identity FAILED — the arithmetic is wrong, stop here")


if __name__ == "__main__":
    main()
