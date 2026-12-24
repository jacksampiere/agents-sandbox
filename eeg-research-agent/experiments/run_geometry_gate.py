"""Geometry gate | Is the blinded evaluation in 1C worth building?

Run from the project root, in this project's own environment (the feature store is already built):

    uv run python experiments/run_geometry_gate.py

One cheap measurement decides whether 1C can be informative. For each representation this reports
the mean lead shift ``D``, the mean treatment shift ``M``, the ratio of their norms and
``cos(D, M)``, each with a leave-one-subject-out spread, on **discovery subjects only**.

This script cannot produce an accuracy. It passes no scoring rule to the out-of-fold runner, so the
blinded task is structurally absent rather than merely unreported: the point of a gate is to decide
whether to build that evaluator, and a gate that quietly ran it first would be no gate at all.

It is a stopping point. A result that says "do not build 1C" is a finding, and 1D consumes it
exactly as it would consume accuracies.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leadshift import PROJECT_ROOT, contrasts, evaluate, features, roster, runio

# --- config (edit here) ---
COHORT = "telemetry"
FEATURE_ROOT = PROJECT_ROOT / "features" / COHORT
SPLIT_PATH = PROJECT_ROOT / "splits" / f"{COHORT}.json"
CONDITION_PATH = PROJECT_ROOT / "splits" / f"{COHORT}_conditions.parquet"
REPRESENTATIONS = ("labram", "cbramod", "spectral")
SEED = 41
N_FLIPS = 2000  # within-subject sign flips for the noise floor of a mean shift

# Labels for the three regimes the design document describes. They name what the numbers mean for a
# reader; they are not decision rules. The build/no-build call is the user's.
RATIO_COMPARABLE = 3.0  # ||D||/||M|| at or below this is "comparable"; far above is "dominated"
COS_LARGE = 0.5  # |cos(D, M)| at or above this makes a fixed-offset correction self-defeating


def read_discovery(representation: str, split: roster.Split) -> contrasts.PairedSet:
    """Load one representation's night vectors and keep the discovery subjects alone.

    The store deliberately holds all 22 subjects, so the filter comes first and the guard second:
    ``assert_discovery`` then proves the filter did its job rather than restating the intent.
    """
    frame, vectors = features.read_paired_frame(FEATURE_ROOT, representation, CONDITION_PATH)
    keep = frame["subject_id"].isin(split.discovery).to_numpy()
    frame, vectors = frame.loc[keep].reset_index(drop=True), vectors[keep]
    split.assert_discovery(frame["subject_id"])
    return contrasts.paired_set(frame, vectors)


def main() -> None:
    run_id = runio.new_run_id("geometry-gate")
    out = runio.run_dir(run_id)
    split = roster.read_split(SPLIT_PATH)
    print(f"run {run_id}\n  results -> {out}")
    print(f"  split digest {split.digest[:12]}, {len(split.discovery)} discovery subjects")
    print("  reserved subjects are not read beyond the split file itself\n")

    summary: list[dict] = []
    fold_frames: list[pd.DataFrame] = []

    with runio.Timer() as total_timer:
        for representation in REPRESENTATIONS:
            pairs = read_discovery(representation, split)

            # Headline: fitted on every discovery subject. Descriptive only — nothing is predicted
            # from it, so the global standardizer that makes coordinates comparable is admissible
            # here in a way it would not be inside the evaluator.
            std = contrasts.fit_standardizer(pairs.observations())
            x = std.apply(pairs.x)
            lead, treatment = contrasts.fit_shifts(x)
            head = contrasts.geometry(lead, treatment)
            c = contrasts.subject_contrasts(x)

            # What a perfect mean correction leaves behind. ||D||/||M|| compares the nuisance with
            # the effect before correction; the corrected rule's problem is the *residual*, since
            # subtracting the cohort mean D removes only the part of each subject's lead shift that
            # D captures. If this residual is itself larger than ||M||, no fixed offset can work.
            residual = float(np.linalg.norm(c.d - lead, axis=1).mean())

            # The quantity the scoring rule actually sees. On a matched-lead view the rule exploits
            # M . m_i; on a switched view, a perfect mean correction still leaves M . (d_i - D) on
            # top of it. Their ratio is what decides whether a switched view carries any signal, and
            # it combines the residual's size with its alignment to M — neither alone is enough.
            signal = np.abs(c.m @ treatment)
            contamination = np.abs((c.d - lead) @ treatment)

            rng = np.random.default_rng(SEED)
            null_m = contrasts.sign_flip_null(c.m, rng, N_FLIPS)
            null_d = contrasts.sign_flip_null(c.d, rng, N_FLIPS)

            # Sensitivity: the same quantities in the store's own coordinates. Standardization
            # changes the metric, so a conclusion that survives both is not an artefact of scaling.
            raw_lead, raw_treatment = contrasts.fit_shifts(pairs.x)
            raw = contrasts.geometry(raw_lead, raw_treatment)

            # Leave-one-subject-out spread, through the same fitting path 1C would use. No scoring
            # rule is passed, so no view is ever scored.
            _, fold_rows = evaluate.run_loso(pairs, SEED, rules=())
            folds = pd.DataFrame(fold_rows).assign(representation=representation)
            fold_frames.append(folds)

            summary.append(
                {
                    "representation": representation,
                    "n_subjects": len(pairs.subjects),
                    "n_dims": pairs.n_dims,
                    "n_dropped_coords": std.n_dropped,
                    "norm_lead_shift": head["norm_lead_shift"],
                    "norm_treatment_shift": head["norm_treatment_shift"],
                    "norm_ratio": head["norm_ratio"],
                    "cos_lead_treatment": head["cos_lead_treatment"],
                    "cos_reason": head["reason"],
                    "norm_ratio_loso_min": folds["norm_ratio"].min(),
                    "norm_ratio_loso_median": folds["norm_ratio"].median(),
                    "norm_ratio_loso_max": folds["norm_ratio"].max(),
                    "cos_loso_min": folds["cos_lead_treatment"].min(),
                    "cos_loso_median": folds["cos_lead_treatment"].median(),
                    "cos_loso_max": folds["cos_lead_treatment"].max(),
                    # Does each subject's own shift point the same way as the cohort's?
                    "mean_cos_subject_lead": folds["cos_subject_lead_shift"].mean(),
                    "mean_cos_subject_treatment": folds["cos_subject_treatment_shift"].mean(),
                    # Across-subject spreads only: h_i is exactly identified per subject.
                    "spread_d": contrasts.spread(c.d),
                    "spread_m": contrasts.spread(c.m),
                    "spread_h_over_spread_d": contrasts.spread(c.h) / contrasts.spread(c.d),
                    "mean_residual_lead": residual,
                    "mean_signal_projection": float(signal.mean()),
                    "mean_contamination_projection": float(contamination.mean()),
                    "contamination_over_signal": float(contamination.mean() / signal.mean()),
                    "frac_subjects_contamination_exceeds_signal": float(
                        (contamination > signal).mean()
                    ),
                    "residual_over_norm_m": residual / head["norm_treatment_shift"],
                    "null_norm_m_median": float(np.median(null_m)),
                    "null_norm_m_p975": float(np.quantile(null_m, 0.975)),
                    "frac_null_m_ge_observed": float(
                        (null_m >= head["norm_treatment_shift"]).mean()
                    ),
                    "null_norm_d_median": float(np.median(null_d)),
                    "frac_null_d_ge_observed": float((null_d >= head["norm_lead_shift"]).mean()),
                    "norm_ratio_unstandardized": raw["norm_ratio"],
                    "cos_unstandardized": raw["cos_lead_treatment"],
                }
            )

    table = pd.DataFrame(summary)
    table.to_parquet(out / "geometry.parquet", index=False)
    folds_all = pd.concat(fold_frames, ignore_index=True)
    folds_all.to_parquet(out / "geometry_folds.parquet", index=False)

    # --- report ------------------------------------------------------------------
    print("[geometry] discovery subjects only, standardized coordinates")
    for r in summary:
        print(f"\n  {r['representation']}  ({r['n_dims']}-d, {r['n_dropped_coords']} dropped)")
        print(
            f"    ||D|| = {r['norm_lead_shift']:.3f}   ||M|| = {r['norm_treatment_shift']:.3f}   "
            f"||D||/||M|| = {r['norm_ratio']:.2f}  "
            f"[LOSO {r['norm_ratio_loso_min']:.2f}-{r['norm_ratio_loso_max']:.2f}]"
        )
        print(
            f"    cos(D, M) = {r['cos_lead_treatment']:+.3f}  "
            f"[LOSO {r['cos_loso_min']:+.3f} to {r['cos_loso_max']:+.3f}]"
        )
        print(
            f"    per-subject alignment: mean cos(d_i, D) = {r['mean_cos_subject_lead']:+.3f}, "
            f"mean cos(m_i, M) = {r['mean_cos_subject_treatment']:+.3f}"
        )
        print(
            f"    mean ||d_i - D|| = {r['mean_residual_lead']:.3f}  ->  "
            f"{r['residual_over_norm_m']:.2f} x ||M|| left after a perfect mean correction"
        )
        print(
            f"    scoring projections: |M.m_i| = {r['mean_signal_projection']:.3f} vs "
            f"|M.(d_i - D)| = {r['mean_contamination_projection']:.3f}  ->  contamination is "
            f"{r['contamination_over_signal']:.2f} x the signal, exceeding it for "
            f"{r['frac_subjects_contamination_exceeds_signal']:.0%} of subjects"
        )
        print(
            f"    sign-flip noise floor: ||M|| null median {r['null_norm_m_median']:.3f}, "
            f"97.5th {r['null_norm_m_p975']:.3f}, "
            f"fraction of draws >= observed {r['frac_null_m_ge_observed']:.3f}  "
            f"(||D|| null median {r['null_norm_d_median']:.3f})"
        )
        print(
            f"    spread(h_i)/spread(d_i) = {r['spread_h_over_spread_d']:.2f}   "
            f"unstandardized: ratio {r['norm_ratio_unstandardized']:.2f}, "
            f"cos {r['cos_unstandardized']:+.3f}"
        )

    print("\n[reading] the design document's three regimes, applied to each representation")
    readings: list[dict] = []
    for r in summary:
        dominated = r["norm_ratio"] > RATIO_COMPARABLE
        parallel = abs(r["cos_lead_treatment"]) >= COS_LARGE
        if parallel:
            verdict = (
                "cos(D, M) is large: subtracting the lead shift necessarily removes treatment "
                "signal, so the fixed-offset rule is self-defeating however 1C is built"
            )
        elif dominated:
            verdict = (
                "the lead shift dominates: cross-lead scoring will sit near chance unless the "
                "correction is nearly exact, and the honest finding is the size of the lead effect"
            )
        else:
            verdict = (
                "the nuisance is comparable to the effect and not parallel to it: the correction "
                "has room to work and 1C can be informative"
            )
        readings.append({"representation": r["representation"], "reading": verdict})
        print(f"  {r['representation']:9s} {verdict}")
    pd.DataFrame(readings).to_parquet(out / "readings.parquet", index=False)

    runio.write_manifest(
        run_id,
        {
            "phase": "geometry gate",
            "cohort": COHORT,
            "split": {
                "digest": split.digest,
                "version": split.version,
                "n_reserved": len(split.reserved),
                "n_discovery": len(split.discovery),
            },
            "inputs": {
                "feature_store": str(FEATURE_ROOT.relative_to(PROJECT_ROOT)),
                "condition_key": str(CONDITION_PATH.relative_to(PROJECT_ROOT)),
                "split_file_sha256": runio.file_sha256(SPLIT_PATH),
                "representations": list(REPRESENTATIONS),
                "n_vectors_per_representation": int(4 * len(split.discovery)),
            },
            "method": {
                "unit": "one pooled vector per (subject, night, lead)",
                "headline_fit": "all discovery subjects, globally standardized, descriptive only",
                "spread": "leave-one-subject-out, standardizer and shifts fitted on the training "
                "subjects of each fold",
                "scoring_rules_run": [],
                "noise_floor": "within-subject sign flips of each per-subject contrast",
                "n_flips": N_FLIPS,
                "reading_thresholds": {
                    "ratio_comparable": RATIO_COMPARABLE,
                    "cos_large": COS_LARGE,
                },
            },
            "seeds": {"presentation": SEED},
            "timing_s": {"total": round(total_timer.seconds, 1)},
            "artifacts": {
                "geometry": "geometry.parquet",
                "folds": "geometry_folds.parquet",
                "readings": "readings.parquet",
            },
            "scope": "no accuracy was computed; 1C is not built",
        },
    )
    print(f"\n[done] {total_timer.seconds:.1f}s; manifest in {out}")
    print("[stop] this is a decision point. 1C is not built and no accuracy exists.")


if __name__ == "__main__":
    main()
