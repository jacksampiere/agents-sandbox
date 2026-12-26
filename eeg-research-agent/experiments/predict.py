"""Phase 1C. Score the frozen discovery cohort and plot paired results."""

import sys
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from experiments.phase1_results import public_results
from leadshift import PROJECT_ROOT, data, evaluate, extract, prediction, runio

SEED = 41
DRAWS = 2000
NAMES = {"spectral": "Spectral", "labram": "LaBraM", "cbramod": "CBraMod"}
COLORS = {"raw": "#a74b20", "corrected": "#006e77"}


def plot_accuracy(summary, path):
    fig = Figure(figsize=(11, 4.4))
    axes = fig.subplots(1, 4, sharey=True)
    metrics = {
        "matched": "Matched",
        "switched": "Switched",
        "FP": "Medication on P",
        "PF": "Medication on F",
    }
    for ax, (metric, title) in zip(axes, metrics.items()):
        ax.set_title(title, fontsize=11, weight="bold")
        ax.axvline(0.5, color="#899398", linestyle="--", lw=1, zorder=0)
        for i, rep in enumerate(NAMES):
            for rule, offset in zip(prediction.RULES, [0.12, -0.12]):
                row = summary.loc[rep, rule, metric]
                y = 2 - i + offset
                ax.hlines(y, row.p025, row.p975, color=COLORS[rule], lw=2)
                ax.scatter(row["mean"], y, color=COLORS[rule], s=42, label=rule.title())
        ax.set(xlim=(-0.06, 1.06), ylim=(-0.5, 2.5), xticks=[0, 0.5, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_yticks([2, 1, 0], NAMES.values())
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("Medication-night accuracy on discovery subjects", weight="bold", fontsize=15)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles[:2],
        labels[:2],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.5,
        0.04,
        "Lines show 95% subject bootstrap intervals for fixed predictions. Dashed lines mark chance.\nThe last two panels separate the switched comparisons by the lead used on the medication night.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.11, right=0.98, top=0.74, bottom=0.2, wspace=0.18)
    fig.savefig(path, dpi=180)


def plot_subjects(scores, path):
    fig = Figure(figsize=(8, 7))
    axes = fig.subplots(1, 3, sharey=True)
    for ax, (rep, title) in zip(axes, NAMES.items()):
        paired = scores.loc[rep].switched.unstack("rule")[list(prediction.RULES)]
        ax.imshow(paired, aspect="auto", cmap="BrBG", vmin=0, vmax=1, interpolation="nearest")
        for (i, j), value in np.ndenumerate(paired.to_numpy()):
            ax.text(
                j,
                i,
                f"{value:.0%}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if value in (0, 1) else "#172326",
            )
        ax.set_title(title, weight="bold", pad=10)
        ax.set_xticks([0, 1], ["Raw", "Corrected"])
        ax.set_yticks(range(len(paired)), paired.index)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.suptitle("Switched accuracy by discovery subject", weight="bold", fontsize=15)
    fig.text(
        0.5,
        0.03,
        "Each cell averages both switch assignments. Ties receive half credit.",
        ha="center",
    )
    fig.subplots_adjust(left=0.15, right=0.97, top=0.88, bottom=0.11, wspace=0.1)
    fig.savefig(path, dpi=180)


def main():
    split = data.read_split(data.SPLIT_PATH)
    root, key = data.current_store()
    run_id = runio.new_run_id("predict")
    out = runio.run_dir(run_id)
    with runio.Timer() as timer:
        frames = []
        for rep in extract.REPRESENTATIONS:
            pairs = data.discovery_pairs(root, key, rep, split)
            rows, _ = evaluate.run_loso(pairs, SEED, rules=prediction.RULES)
            frames.append(pd.DataFrame(rows).assign(representation=rep))
        views = pd.concat(frames, ignore_index=True)
        # Orient margins only after blinded scoring. Positive now means medication won.
        views["margin"] = np.where(views.treatment_first, views.signed, -views.signed)
        scores = prediction.subject_scores(views, split.discovery)
        summary = prediction.summarize(scores, SEED, DRAWS)
        # Half accuracy can mean one correct assignment or two ties.
        tied = (scores.FP == 0.5) | (scores.PF == 0.5)
        outcomes = (
            pd.DataFrame(
                {
                    "both_correct": scores.switched == 1,
                    "one_correct": (scores.switched == 0.5) & ~tied,
                    "neither_correct": scores.switched == 0,
                    "any_tie": tied,
                }
            )
            .groupby(level=["representation", "rule"])
            .sum()
        )
        outcomes.to_csv(out / "switch_counts.csv")
        views.to_parquet(out / "views.parquet", index=False)
        scores.reset_index().to_csv(out / "subjects.csv", index=False)
        summary.reset_index().to_csv(out / "summary.csv", index=False)
        plot_accuracy(summary, out / "accuracy.png")
        plot_subjects(scores, out / "subjects.png")

    runio.write_manifest(
        run_id,
        {
            "phase": "1c",
            "split": {"digest": split.digest, "n_discovery": len(split.discovery)},
            "exclusions": [],
            "inputs": {
                "feature_store": str(root.relative_to(PROJECT_ROOT)),
                "sha256": {
                    str(p.relative_to(PROJECT_ROOT)): runio.file_sha256(p)
                    for p in [key, data.SPLIT_PATH, *sorted(root.glob("*/*.parquet"))]
                },
            },
            "rules": prediction.RULES,
            "standardize": True,
            "tie_tolerance": evaluate.TIE_TOL,
            "seeds": {"presentation": SEED, "bootstrap": SEED},
            "bootstrap_draws": DRAWS,
            "timing_s": {"total": timer.seconds},
            "artifacts": sorted(p.name for p in out.iterdir()),
        },
    )
    with public_results(out, "prediction") as stage:
        for name in ("summary.csv", "switch_counts.csv", "accuracy.png"):
            copyfile(out / name, stage / name)
        numbered = scores.reset_index()
        numbered["subject_id"] = numbered.subject_id.rank(method="dense").astype(int)
        plot_subjects(numbered.set_index(scores.index.names).sort_index(), stage / "subjects.png")
    print(summary["mean"].unstack("metric").round(4).to_string())
    print(f"Discovery predictions and figures saved to {out}")


if __name__ == "__main__":
    main()
