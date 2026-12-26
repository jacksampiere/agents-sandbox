"""Synthetic timelines and paired predictions only."""

import numpy as np
import pandas as pd

from experiments import observation_duration as study
from leadshift import contrasts, evaluate, extract


def test_nested_elapsed_windows_and_empty_pairs():
    epoch = np.r_[0:25, 95:120]
    arrays = {
        m: np.broadcast_to(epoch[:, None, None], (len(epoch), 2, 5))
        for m in extract.REPRESENTATIONS
    }
    night = (epoch, np.repeat("N2", len(epoch)), arrays)
    pair = [night, night]
    plan = study.schedule({"A": pair})
    pd.testing.assert_frame_equal(plan, study.schedule({"A": pair}))
    rows = list(plan[plan.draw == 0].itertuples())
    for row, minutes in zip(rows, study.MINUTES):
        assert row.start0 == row.start1 == 60 - minutes
        assert row.stop0 == row.stop1 == 60 + minutes
    assert study.pool(pair, rows[0])[0] is None
    x, info = study.pool(pair, rows[-1])
    assert info["epochs1"] == 50
    np.testing.assert_allclose(x["spectral"], 59.5)
    assert len(list(study.score(None, dict.fromkeys(study.METHODS, (None, None, None)), {}))) == 32


def test_synthetic_folds_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "REPEATS", 6)
    rng = np.random.default_rng(9)
    nights = {}
    for s in "ABCD":
        nights[s] = []
        for n in (200, 320):
            values = {m: rng.normal(size=(n, 2, 5)) for m in extract.REPRESENTATIONS}
            nights[s].append((np.arange(n), rng.choice(["N1", "REM"], size=n), values))
    plan = study.schedule(nights).sort_values("draw", kind="stable")
    full = {
        r.subject_id: study.pool(nights[r.subject_id], r)[0]
        for r in plan[plan.draw == -1].itertuples()
    }
    fitted = study.fit(full)
    generators = {m: np.random.default_rng(study.SEED) for m in study.METHODS}
    views = []
    windows = []
    for row in plan.itertuples(index=False):
        x, info = study.pool(nights[row.subject_id], row)
        windows.append({**row._asdict(), **info})
        for result in study.score(x, fitted[row.subject_id], generators):
            views.append({**{k: getattr(row, k) for k in study.KEYS}, **result})
    views = pd.DataFrame(views)
    refs = []
    pairs_by_method = {}
    for m in extract.REPRESENTATIONS:
        pairs = contrasts.PairedSet(tuple(full), np.stack([v[m] for v in full.values()]))
        reference, _ = evaluate.run_loso(pairs, study.SEED)
        pairs_by_method[m] = pairs
        refs.append(pd.DataFrame(reference).assign(representation=m))
    path = tmp_path / "views.parquet"
    pd.concat(refs).to_parquet(path, index=False)
    monkeypatch.setattr(study.data, "current_store", lambda: (None, None))
    monkeypatch.setattr(
        study.data, "discovery_pairs", lambda root, key, m, split: pairs_by_method[m]
    )
    monkeypatch.setattr(study, "ARCHIVE", tmp_path)
    monkeypatch.setattr(study, "SWITCH_COUNTS", {})
    full_views = views[views.draw == -1]
    scalar = full_views[(full_views.method == study.SIGMA) & (full_views.rule == "raw")].copy()
    scalar["signed"] *= -1
    scalar["treatment_first"] = ~scalar.treatment_first
    (tmp_path / "C/01").mkdir(parents=True)
    scalar.to_json(
        tmp_path / "C/01/predictions.jsonl", orient="records", lines=True, double_precision=15
    )
    study.check_full(full, full_views, None, path)
    summary, subject, scores = study.summarize(views, pd.DataFrame(windows))
    np.testing.assert_allclose(
        subject.matched_loss + subject.extra_gap, subject.switched_loss, atol=1e-12
    )
    assert (summary.loc[("vs_sigma", study.SIGMA, "raw"), :] == 0).all().all()
    assert set(study.diagnostics(scores).diagnostic) == {"time", "imbalance"}
    study.plot(summary, tmp_path)
    assert len(list(tmp_path.glob("*.png"))) == 3
