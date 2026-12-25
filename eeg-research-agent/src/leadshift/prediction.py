"""Paired discovery summaries. Each subject has equal weight in every comparison."""

import numpy as np
import pandas as pd

from leadshift import evaluate, extract

RULES = ("raw", "corrected")


def subject_scores(views, subjects):
    """Require one complete, identically presented set of views per method."""
    keys = ["representation", "rule", "subject_id"]
    expected = pd.MultiIndex.from_product(
        [extract.REPRESENTATIONS, RULES, sorted(subjects), evaluate.VIEWS],
        names=[*keys, "view"],
    )
    actual = views.set_index(expected.names).index
    if not actual.is_unique or not actual.sort_values().equals(expected.sort_values()):
        raise ValueError("Incomplete or duplicate discovery predictions")
    presentation = ["first_lead", "second_lead", "treatment_first"]
    if (views.groupby(["subject_id", "view"])[presentation].nunique() != 1).any().any():
        raise ValueError("Presentation differs between methods")
    if not np.isfinite(views.signed).all() or not views.credit.isin([0, 0.5, 1]).all():
        raise ValueError("Invalid prediction score or credit")

    scores = views.pivot(index=keys, columns="view", values="credit")
    matched = scores[["FF", "PP"]]
    if not matched.xs("raw", level="rule").equals(matched.xs("corrected", level="rule")):
        raise ValueError("Correction changed a matched prediction")
    scores["matched"] = (scores.FF + scores.PP) / 2
    scores["switched"] = (scores.FP + scores.PF) / 2
    scores["gap"] = scores.matched - scores.switched
    return scores


def summarize(scores, seed, draws):
    """Resample the same subject rows for every metric, including paired differences."""
    columns = {}
    for rep in extract.REPRESENTATIONS:
        for rule in RULES:
            method = scores.loc[rep, rule, :]
            for metric in method:
                columns[rep, rule, metric] = method[metric]
            if rep != extract.SPECTRAL:
                baseline = scores.loc[extract.SPECTRAL, rule, :]
                columns[rep, rule, "vs_spectral"] = method.switched - baseline.switched
        columns[rep, "corrected", "gain"] = (
            columns[rep, "corrected", "switched"] - columns[rep, "raw", "switched"]
        )

    table = pd.DataFrame(columns)
    values = table.to_numpy()
    n = len(values)
    sample = np.random.default_rng(seed).integers(n, size=(draws, n))
    means = values[sample].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5], axis=0)
    omitted = (values.sum(axis=0) - values) / (n - 1)
    return pd.DataFrame(
        {
            "mean": values.mean(axis=0),
            "p025": low,
            "p975": high,
            "omit_min": omitted.min(axis=0),
            "omit_max": omitted.max(axis=0),
        },
        index=table.columns.set_names(["representation", "rule", "metric"]),
    )
