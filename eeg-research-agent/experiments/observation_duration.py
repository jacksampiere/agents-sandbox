"""Discovery only. Fit on whole nights and vary the elapsed time available for prediction."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from leadshift import (
    LEADS,
    PROJECT_ROOT,
    contrasts,
    data,
    evaluate,
    extract,
    features,
    replay,
    runio,
)

MINUTES = (5, 15, 30, 60)
REPEATS = 100
WINDOW_SEED = 42
SEED = 41  # Phase 1 presentation and bootstrap, separate generators
DRAWS = 2000
SIGMA = "sigma_theta"
METHODS = {
    SIGMA: "Sigma − theta",
    "spectral": "Five bands",
    "cbramod": "CBraMod",
    "labram": "LaBraM",
}
RULES = ("raw", "corrected")
SWITCH_COUNTS = {"spectral": [18, 27], "cbramod": [25, 28], "labram": [19, 20], SIGMA: [32]}
RESULTS = PROJECT_ROOT / "results"
ARCHIVE = RESULTS / "investigation-01"
KEYS = ["subject_id", "duration", "draw"]
GROUP = ["method", "rule", "duration"]


def read_night(folder, alias, condition):
    leads = []
    for lead in LEADS:
        path = Path(alias) / f"{condition}_{lead}.npz"
        with np.load(folder / "common" / path) as common, np.load(folder / "extra" / path) as extra:
            if not leads:
                epoch, stage = common["epoch"], common["stage"]
                if (
                    epoch[0] != 0
                    or (np.diff(epoch) <= 0).any()
                    or not set(stage) <= set(features.SLEEP_STAGES)
                ):
                    raise ValueError("Invalid sleep timeline")
            np.testing.assert_array_equal(epoch, common["epoch"])
            np.testing.assert_array_equal(stage, common["stage"])
            leads.append(
                {"spectral": common["bands"], "labram": extra["z1"], "cbramod": extra["z2"]}
            )
    arrays = {m: np.stack([lead[m] for lead in leads], axis=1) for m in extract.REPRESENTATIONS}
    if any(len(x) != len(epoch) or not np.isfinite(x).all() for x in arrays.values()):
        raise ValueError("Invalid epoch features")
    return epoch, stage, arrays


def schedule(nights):
    """One jittered draw per stratum. All lengths share the same center in each night."""
    rng = np.random.default_rng(WINDOW_SEED)
    rows = []
    for sid, pair in nights.items():
        locations = (rng.permutation(REPEATS) + rng.random(REPEATS)) / REPEATS
        spans = [int(epoch[-1]) + 1 for epoch, _, _ in pair]
        radius = max(MINUTES)  # 30 s bins, so half-width in bins equals minutes
        if min(spans) < 2 * radius:
            raise ValueError("Night too short for nested intervals")
        for draw, u in enumerate(locations):
            centers = [radius + int(u * (span - 2 * radius + 1)) for span in spans]
            for minutes in MINUTES:
                rows.append(
                    (
                        sid,
                        str(minutes),
                        draw,
                        u,
                        centers[0] - minutes,
                        centers[0] + minutes,
                        centers[1] - minutes,
                        centers[1] + minutes,
                    )
                )
        rows.append((sid, "full", -1, np.nan, 0, spans[0], 0, spans[1]))
    return pd.DataFrame(rows, columns=[*KEYS, "location", "start0", "stop0", "start1", "stop1"])


def pool(pair, row):
    """Slice once per night using elapsed epoch positions, keeping internal gaps."""
    info = {}
    values = []
    proportions = []
    for i, ((epoch, stage, arrays), bounds) in enumerate(
        zip(pair, [(row.start0, row.stop0), (row.start1, row.stop1)])
    ):
        lo, hi = epoch.searchsorted(bounds)
        info[f"epochs{i}"] = hi - lo
        if hi == lo:
            continue
        fractions = [(stage[lo:hi] == s).mean() for s in features.SLEEP_STAGES]
        info.update({f"{s}_{i}": p for s, p in zip(features.SLEEP_STAGES, fractions)})
        proportions.append(np.array(fractions))
        values.append({m: x[lo:hi].mean(axis=0, dtype=float) for m, x in arrays.items()})
    if len(values) < 2:
        return None, info
    info["stage_distance"] = np.abs(proportions[0] - proportions[1]).sum() / 2
    x = {m: np.stack([v[m] for v in values]) for m in extract.REPRESENTATIONS}
    x[SIGMA] = x["spectral"][..., [3]] - x["spectral"][..., [1]]
    return x, info


def fit(full):
    fitted = {}
    for fold in contrasts.loso_folds(full):
        fitted[fold.test] = {}
        for method in METHODS:
            train = np.stack([full[s][method] for s in fold.train])
            std = None
            if method != SIGMA:
                std = contrasts.fit_standardizer(train.reshape(-1, train.shape[-1]))
                train = std.apply(train)
            shift, direction = contrasts.fit_shifts(train)
            fitted[fold.test][method] = std, shift, np.ones(1) if method == SIGMA else direction
    return fitted


def score(x, fitted, rng):
    for m, (std, shift, direction) in fitted.items():
        if x is None:
            for rule in RULES:
                for view in evaluate.VIEWS:
                    yield {
                        "method": m,
                        "rule": rule,
                        "view": view,
                        "credit": 0.5,
                        "reason": "empty pair",
                    }
            continue
        held = x[m] if std is None else std.apply(x[m])
        views = evaluate.make_views(held, rng[m])
        for offset in (None, shift):
            for result in evaluate.score_views(views, direction, offset):
                yield dict(method=m, **result)


def check_full(full, predictions, split, reference):
    for m in extract.REPRESENTATIONS:
        pairs = data.discovery_pairs(*data.current_store(), m, split)
        np.testing.assert_allclose(
            np.stack([full[s][m] for s in pairs.subjects]), pairs.x, rtol=1e-5, atol=1e-6
        )
    expected = pd.read_parquet(reference).rename(columns={"representation": "method"})
    actual = predictions[predictions.method != SIGMA]
    keys = ["subject_id", "method", "rule", "view"]
    a, b = [frame.set_index(keys).sort_index() for frame in (actual, expected)]
    pd.testing.assert_index_equal(a.index, b.index)
    for col in ["credit", "treatment_first", "first_lead", "second_lead"]:
        np.testing.assert_array_equal(a[col], b[col])
    np.testing.assert_allclose(a.signed, b.signed, rtol=1e-5, atol=1e-6)
    # C/01 used a different presentation seed. Orient both margins to intervention.
    agent = pd.read_json(ARCHIVE / "C/01/predictions.jsonl", lines=True)
    scalar = predictions[(predictions.method == SIGMA) & (predictions.rule == "raw")]
    a, b = [frame.set_index(["subject_id", "view"]).sort_index() for frame in (scalar, agent)]
    pd.testing.assert_index_equal(a.index, b.index)
    np.testing.assert_array_equal(a.credit, b.credit)
    np.testing.assert_allclose(
        *[t.signed * np.where(t.treatment_first, 1, -1) for t in (a, b)], atol=1e-10
    )
    counts = (
        predictions[predictions.view.isin(["FP", "PF"])].groupby(["method", "rule"]).credit.sum()
    )
    for method, targets in SWITCH_COUNTS.items():
        for rule, target in zip(RULES, targets):
            if counts[method, rule] != target:
                raise ValueError("Full-night switched counts changed")


def summarize(views, windows):
    scores = views.pivot(index=[*KEYS, "method", "rule"], columns="view", values="credit")
    if len(scores) != len(windows) * len(METHODS) * 2 or scores.isna().any().any():
        raise ValueError("Incomplete paired scores")
    scores["matched"] = (scores.FF + scores.PP) / 2
    scores["switched"] = (scores.FP + scores.PF) / 2
    scores["gap"] = scores.matched - scores.switched
    scores = scores.reset_index().merge(windows, on=KEYS, validate="many_to_one")
    valid = (scores.epochs0 > 0) & (scores.epochs1 > 0)
    scores["conditional"] = scores.switched.where(valid)
    scores["empty"] = ~valid
    metrics = [*evaluate.VIEWS, "matched", "switched", "gap", "conditional", "empty"]
    groups = scores.groupby(["subject_id", *GROUP])
    subject = groups[metrics].mean()
    subject["window_sd"] = groups.switched.std(ddof=0)
    subject["half_difference"] = (
        scores[scores.draw >= 0]
        .assign(half=lambda d: d.draw >= REPEATS // 2)
        .groupby(["subject_id", *GROUP, "half"])
        .switched.mean()
        .unstack()
        .diff(axis=1)
        .iloc[:, -1]
    )
    # Every subtraction precedes resampling. The two losses sum to switched loss.
    s = subject.switched

    def paired(series, **fixed):
        idx = subject.index.to_frame(index=False).assign(**fixed)
        return series.reindex(pd.MultiIndex.from_frame(idx)).to_numpy()

    subject["matched_loss"] = paired(subject.matched, duration="full") - subject.matched
    subject["extra_gap"] = subject.gap - paired(subject.gap, duration="full")
    subject["switched_loss"] = paired(s, duration="full") - s
    subject["correction_gain"] = paired(s, rule="corrected") - paired(s, rule="raw")
    subject["vs_spectral"] = s - paired(s, method="spectral")
    subject["vs_sigma_same_rule"] = s - paired(s, method=SIGMA)
    subject["vs_sigma"] = s - paired(s, method=SIGMA, rule="raw")
    subject["change_vs_sigma"] = subject.vs_sigma - paired(subject.vs_sigma, duration="full")
    table = subject.unstack(GROUP).dropna(axis=1, how="all")
    if table.isna().any().any():
        raise ValueError("Undefined subject mean")
    n = len(table)
    sample = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    weights = np.stack([np.bincount(row, minlength=n) for row in sample]) / n
    low, high = np.percentile(weights @ table.to_numpy(), [2.5, 97.5], axis=0)
    omitted = (table.sum() - table) / (n - 1)
    summary = pd.DataFrame(
        {
            "mean": table.mean(),
            "p025": low,
            "p975": high,
            "omit_min": omitted.min(),
            "omit_max": omitted.max(),
        }
    )
    summary.index.names = ["metric", *GROUP]
    return summary.sort_index(), subject, scores


def diagnostics(scores):
    short = scores[scores.draw >= 0].copy()
    short["time"] = pd.cut(
        short.location,
        [0, 1 / 3, 2 / 3, 1],
        labels=["early", "middle", "late"],
        include_lowest=True,
    )
    short["imbalance"] = pd.cut(
        short.stage_distance,
        [0, 1 / 3, 2 / 3, 1.000001],
        labels=["low", "medium", "high"],
        include_lowest=True,
    )
    columns = ["matched", "switched", "gap", "epochs0", "epochs1", "stage_distance", "empty"]
    frames = []
    for kind in ["time", "imbalance"]:
        means = short.groupby([*GROUP, kind, "subject_id"], observed=True)[columns].mean()
        g = means.groupby([*GROUP, kind], observed=True)
        frames.append(
            g.mean()
            .assign(subjects=g.size(), diagnostic=kind)
            .rename_axis(index={kind: "bin"})
            .reset_index()
        )
    return pd.concat(frames, ignore_index=True)


def plot(summary, out):
    durations = [*map(str, MINUTES), "full"]
    x = np.arange(len(durations))
    colors = ["#142e46", "#bc5913", "#007970", "#8147a1"]
    for metric, title, filename in [
        ("switched", "Which night involved medication?  ·  Switched leads", "accuracy.png"),
        ("vs_sigma", "Switched accuracy relative to uncalibrated sigma − theta", "differences.png"),
    ]:
        difference = metric == "vs_sigma"
        fig = Figure(figsize=(10, 4.6), layout="constrained")
        axes = fig.subplots(1, 2, sharey=True)
        for ax, rule in zip(axes, RULES):
            ax.axhline(0 if difference else 0.5, color="#798490", ls="--", lw=1)
            for i, (m, label) in enumerate(METHODS.items()):
                t = summary.loc[(metric, m, rule), :].loc[durations]
                pos = x + (i - 1.5) * 0.06
                ax.vlines(pos, t.p025, t.p975, color=colors[i], alpha=0.65)
                ax.plot(pos, t["mean"], "o-", color=colors[i], label=label, ms=5)
            ax.set(title="Raw" if rule == "raw" else "Lead offset removed")
            if not difference:
                ax.set_ylim(-0.02, 1.03)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            else:
                ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}")
        axes[0].set_ylabel("Difference (percentage points)" if difference else "Accuracy")
        fig.suptitle(title, weight="bold")
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="outside lower center",
            ncols=4,
            frameon=False,
            title="Bars show 95% subject bootstrap intervals for fixed predictions.",
            title_fontsize=9,
        )
        for ax in axes:
            ax.set(xticks=x, xticklabels=durations, xlabel="Minutes per night or full night")
            ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(out / filename, dpi=160)
    fig = Figure(figsize=(10, 6.5), layout="constrained")
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    for ax, (m, label) in zip(axes.flat, METHODS.items()):
        ax.axhline(0.5, color="#798490", ls="--", lw=1)
        for metric, rule, name, style, color in [
            ("matched", "raw", "Matched", "o-", "#142e46"),
            ("switched", "raw", "Switched, raw", "s--", "#bc5913"),
            ("switched", "corrected", "Switched, corrected", "^-", "#007970"),
        ]:
            ax.plot(
                x,
                summary.loc[(metric, m, rule), :].loc[durations, "mean"],
                style,
                color=color,
                label=name,
                ms=5,
            )
        ax.set(title=label, xticks=x, xticklabels=durations, ylim=(-0.02, 1.04))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("How much does switching leads cost?", weight="bold")
    for ax in axes[-1]:
        ax.set_xlabel("Minutes per night or full night")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    fig.savefig(out / "leads.png", dpi=160)


def main():
    batch = json.loads((ARCHIVE / "config.json").read_text())
    folder = runio.RUNS_ROOT / batch["export"]
    provenance = json.loads((RESULTS / "provenance.json").read_text())
    reference = runio.RUNS_ROOT / provenance["prediction"]["run_id"] / "views.parquet"
    manifest = folder / "manifest.json"
    if (
        runio.file_sha256(manifest) != batch["data_sha256"]
        or json.loads(manifest.read_text())["inputs"] != provenance["input_sha256"]
    ):
        raise ValueError("Discovery export differs from reviewed evidence")
    aliases = replay.load_export(folder)
    split = data.read_split(data.SPLIT_PATH)
    nights = {
        s: [read_night(folder, aliases[s], c) for c in replay.CONDITIONS]
        for s in sorted(split.discovery)
    }
    rid = runio.new_run_id("duration")
    out = runio.run_dir(rid)
    print(out, flush=True)
    plan = schedule(nights)
    plan.to_csv(out / "schedule.csv", index=False)
    windows = []
    rows = []
    full = {}
    rng = {m: np.random.default_rng(SEED) for m in METHODS}
    for row in plan[plan.draw == -1].itertuples(index=False):
        full[row.subject_id], info = pool(nights[row.subject_id], row)
        windows.append({**row._asdict(), **info})
    fitted = fit(full)
    for sid, x in full.items():
        rows.extend(
            dict(subject_id=sid, duration="full", draw=-1, **r) for r in score(x, fitted[sid], rng)
        )
    check_full(full, pd.DataFrame(rows), split, reference)
    print("Full-night regression checks passed.", flush=True)
    for row in plan[plan.draw >= 0].itertuples(index=False):
        x, info = pool(nights[row.subject_id], row)
        windows.append({**row._asdict(), **info})
        rows.extend(
            dict(subject_id=row.subject_id, duration=row.duration, draw=row.draw, **r)
            for r in score(x, fitted[row.subject_id], rng)
        )
    views = pd.DataFrame(rows)
    windows = pd.DataFrame(windows)
    views.to_parquet(out / "views.parquet", index=False)
    windows.to_csv(out / "windows.csv", index=False)
    summary, subject, scores = summarize(views, windows)
    summary.to_csv(out / "summary.csv")
    subject.to_csv(out / "subjects.csv")
    diagnostics(scores).to_csv(out / "diagnostics.csv", index=False)
    plot(summary, out)
    runio.write_manifest(
        rid,
        {
            "split": split.digest,
            "export": batch["export"],
            "minutes": MINUTES,
            "repeats": REPEATS,
            "seeds": {"windows": WINDOW_SEED, "presentation": SEED, "bootstrap": SEED},
            "bootstrap_draws": DRAWS,
            "training": "full nights",
            "empty_credit": 0.5,
            "tie_tolerance": evaluate.TIE_TOL,
            "sha256": {
                str(p.relative_to(PROJECT_ROOT)): runio.file_sha256(p)
                for p in [
                    Path(__file__).resolve(),
                    manifest,
                    reference,
                    ARCHIVE / "C/01/predictions.jsonl",
                    out / "schedule.csv",
                ]
            },
        },
    )
    print(summary.loc["switched", "mean"].unstack("duration").round(3))
    print("Saved", out)


if __name__ == "__main__":
    main()
