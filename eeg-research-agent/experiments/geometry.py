"""Describe discovery geometry without scoring any real night pair."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from experiments.phase1_results import public_results
from leadshift import PROJECT_ROOT, contrasts, data, evaluate, extract, runio

SEED = 41
N_FLIPS = 2000


def summarize(pairs, representation):
    """Fit descriptive shifts on discovery. Use separate training folds for alignment."""
    std = contrasts.fit_standardizer(pairs.observations())
    x = std.apply(pairs.x)
    lead, treatment = contrasts.fit_shifts(x)
    head = contrasts.geometry(lead, treatment)
    c = contrasts.subject_contrasts(x)

    residual = float(np.linalg.norm(c.d - lead, axis=1).mean())

    signal = np.abs(c.m @ treatment)
    contamination = np.abs((c.d - lead) @ treatment)

    rng = np.random.default_rng(SEED)
    null_m = contrasts.sign_flip_null(c.m, rng, N_FLIPS)
    null_d = contrasts.sign_flip_null(c.d, rng, N_FLIPS)

    raw_lead, raw_treatment = contrasts.fit_shifts(pairs.x)
    raw = contrasts.geometry(raw_lead, raw_treatment)

    _, fold_rows = evaluate.run_loso(pairs, SEED, rules=())
    folds = pd.DataFrame(fold_rows).assign(representation=representation)

    summary = {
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
        "mean_cos_subject_lead": folds["cos_subject_lead_shift"].mean(),
        "mean_cos_subject_treatment": folds["cos_subject_treatment_shift"].mean(),
        "spread_d": contrasts.spread(c.d),
        "spread_m": contrasts.spread(c.m),
        "spread_h_over_spread_d": contrasts.spread(c.h) / contrasts.spread(c.d),
        "mean_residual_lead": residual,
        "mean_signal_projection": float(signal.mean()),
        "mean_contamination_projection": float(contamination.mean()),
        "contamination_over_signal": float(contamination.mean() / signal.mean()),
        "frac_subjects_contamination_exceeds_signal": float((contamination > signal).mean()),
        "residual_over_norm_m": residual / head["norm_treatment_shift"],
        "null_norm_m_median": float(np.median(null_m)),
        "null_norm_m_p975": float(np.quantile(null_m, 0.975)),
        "frac_null_m_ge_observed": float((null_m >= head["norm_treatment_shift"]).mean()),
        "null_norm_d_median": float(np.median(null_d)),
        "frac_null_d_ge_observed": float((null_d >= head["norm_lead_shift"]).mean()),
        "norm_ratio_unstandardized": raw["norm_ratio"],
        "cos_unstandardized": raw["cos_lead_treatment"],
    }
    return summary, folds


def main():
    split = data.read_split(data.SPLIT_PATH)
    root, key = data.current_store()
    run_id = runio.new_run_id("geometry")
    out = runio.run_dir(run_id)
    summaries, folds = [], []
    with runio.Timer() as timer:
        for rep in extract.REPRESENTATIONS:
            pairs = data.discovery_pairs(root, key, rep, split)
            summary, fold = summarize(pairs, rep)
            summaries.append(summary)
            folds.append(fold)

    table = pd.DataFrame(summaries)
    table.to_parquet(out / "geometry.parquet", index=False)
    pd.concat(folds, ignore_index=True).to_parquet(out / "geometry_folds.parquet", index=False)
    runio.write_manifest(
        run_id,
        {
            "phase": "geometry",
            "split": {"digest": split.digest, "n_discovery": len(split.discovery)},
            "inputs": {
                "feature_store": str(root.relative_to(PROJECT_ROOT)),
                "sha256": {
                    str(p.relative_to(PROJECT_ROOT)): runio.file_sha256(p)
                    for p in [key, data.SPLIT_PATH, *sorted(root.glob("*/*.parquet"))]
                },
            },
            "seeds": {"sign_flips": SEED},
            "n_flips": N_FLIPS,
            "timing_s": {"total": timer.seconds},
            "artifacts": {"geometry": "geometry.parquet", "folds": "geometry_folds.parquet"},
        },
    )
    with public_results(out, "geometry") as stage:
        table.to_csv(stage / "summary.csv", index=False)
    print(
        table[
            [
                "representation",
                "n_subjects",
                "norm_ratio",
                "cos_lead_treatment",
                "contamination_over_signal",
                "mean_cos_subject_treatment",
            ]
        ].to_string(index=False)
    )
    print(f"Discovery geometry saved to {out}")


if __name__ == "__main__":
    main()
