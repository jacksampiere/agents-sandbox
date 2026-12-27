"""Synthetic fixtures and optional discovery-only parity checks. Never open reserved files."""

import json
import os

import numpy as np
import pandas as pd
import pytest

from experiments import heldout as h
from leadshift import contrasts, data, evaluate, extract, features, replay, sparse


def test_freeze(tmp_path):
    h.freeze(tmp_path, {"seed": 1})
    h.freeze(tmp_path, {"seed": 1})
    with pytest.raises(ValueError, match="Frozen"):
        h.freeze(tmp_path, {"seed": 2})
    (tmp_path / "manifest.json").touch()
    with pytest.raises(RuntimeError, match="complete"):
        h.freeze(tmp_path, {"seed": 1})


def test_fixed_score_parity():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(5, 2, 2, 5))
    pairs = contrasts.PairedSet(tuple("abcde"), x)
    rows, _ = evaluate.run_loso(pairs, 57, rules=("corrected",))
    order = np.random.default_rng(57)
    actual = []
    for fold in contrasts.loso_folds(pairs.subjects):
        fit = h.fit_fixed(pairs.select(fold.train))
        held = pairs.subject(fold.test)
        records = {(i, l): held[i, j] for i in range(2) for j, l in enumerate(h.LEADS)}
        for v in evaluate.make_views(held, order):
            actual.append(h.fixed_score(records, v, fit).signed)
    np.testing.assert_allclose(actual, [row["signed"] for row in rows])


def test_paired_reports():
    rows = []
    for s in range(1, 7):
        for m in [h.BASE, *h.KEYS, *h.SLOTS]:
            for v in evaluate.VIEWS:
                for d in range(2):
                    c = 0.5 if d else float(m == "B/04" and s == 1 and v == "FP")
                    rows.append(
                        {
                            "subject": s,
                            "method": m,
                            "view": v,
                            "draw": d,
                            "empty": bool(d),
                            "start0": 10,
                            "start1": 12,
                            "treatment_first": True,
                            "credit": c,
                        }
                    )
    rows = pd.DataFrame(rows)
    sub, summary, paired = h.reports(rows, 6, 2)
    assert sub.loc[("B/04", 1), "gain"] == 0.25
    assert summary.loc["B", "gain"] == pytest.approx(0.25 / 30)
    assert paired.loc["B minus A", "mean"] == pytest.approx(0.25 / 30)
    assert paired.loc["B minus A", "omit_min"] == pytest.approx(0)
    assert paired.loc["B minus A", "omit_max"] == pytest.approx(0.01)
    with pytest.raises(ValueError, match="Incomplete"):
        h.reports(rows.iloc[1:], 6, 2)
    rows.loc[0, "start0"] = 13
    with pytest.raises(ValueError, match="Unpaired"):
        h.reports(rows, 6, 2)


def test_window_and_empty():
    epochs = np.r_[0:6, 90:160]
    bands = np.zeros((len(epochs), 5))
    pair = [
        {
            lead: {
                "epoch": epochs,
                "bands": bands + i * np.array([0, 0, 0, 1, 0]),
                "z1": bands,
                "z2": bands,
            }
            for lead in h.LEADS
        }
        for i in range(2)
    ]
    views = evaluate.make_views(np.zeros((2, 2, 1)), np.random.default_rng(5))
    plan = [(1, 0, [10, 10], views), (1, 1, [85, 85], views)]
    rows = list(h.score_method([pair], plan, h.BASE))
    assert [r["credit"] for r in rows] == [0.5] * 4 + [1.0] * 4

    def check(wire, first):
        from tests.test_sparse import unpack

        for r in unpack(wire):
            assert set(r) == {"epoch", "lead", "bands"}
            np.testing.assert_array_equal(r["epoch"], np.arange(5, 30))
        return 0, 0.5

    list(h.score_method([pair], plan, "A/01", predict=check))
    assert len(list(h.schedule([pair] * 6, 100))) == 600


@pytest.mark.skipif(os.getenv("HELDOUT_SMOKE") != "1", reason="Discovery replay in local Docker")
def test_discovery_archive():
    protocol, split, folder, codes = h.preflight()
    aliases = replay.load_export(folder)
    fold = contrasts.loso_folds(split.discovery)[0]
    pair = sparse.load_pair(folder, aliases[fold.test], "B")

    # Replay the first three archived draws, including their recorded presentation.
    def archived(slot):
        with (h.BATCH / slot / "predictions.jsonl").open() as stream:
            return [json.loads(next(stream)) for _ in range(12)]

    ref = archived("A/01")
    plan = []
    for i in range(0, 12, 4):
        block = ref[i : i + 4]
        assert all(r["subject_id"] == fold.test for r in block)
        views = []
        for r in block:
            a, b = r["view"]
            if r["treatment_first"]:
                a, b = b, a
            views.append(evaluate.View(r["view"], None, a, None, b, r["treatment_first"]))
        plan.append((1, i // 4, block[0]["starts"], views))
    with replay.training(folder, aliases, fold, "B") as train:
        rows = h.score([pair], plan, {}, codes, train, protocol["image"])
    for slot in [h.BASE, *h.SLOTS]:
        answers = ref if slot == h.BASE else archived(slot)
        key = "baseline_" if slot == h.BASE else ""
        actual = rows[rows.method == slot]
        np.testing.assert_allclose(
            actual.signed, [r[key + "signed"] for r in answers], atol=1e-12, rtol=1e-12
        )
        np.testing.assert_array_equal(actual.credit, [r[key + "credit"] for r in answers])


@pytest.mark.skipif(
    os.getenv("HELDOUT_SMOKE") != "1", reason="Sibling extraction on discovery only"
)
def test_discovery_extraction(tmp_path):
    from eeg_explorer import sleep_edf

    protocol, split, folder, _ = h.preflight()
    sid = min(split.discovery)
    root, key = data.current_store()
    labels = features.read_condition_key(key, subjects=[sid])
    night = int(labels.loc[labels.condition == "placebo", "night"].item())
    # Give the loader a single discovery night, without listing the cohort.
    dest = tmp_path / "sleep-telemetry"
    dest.mkdir()
    for f in (extract.DATA_ROOT / dest.name).glob(f"ST7{sid[-2:]}{night}*.edf"):
        (dest / f.name).symlink_to(f)
    (record,) = sleep_edf.find_records(tmp_path)
    assert record.subject_id == sid
    adapters = extract.load_adapters()
    assert extract.encoder_weight_hashes(adapters) == protocol["weights"]
    assert extract.preprocessing_facts() == protocol["preprocessing"]
    refs = {m: data.discovery_pairs(root, key, m, split).subject(sid)[0] for m in h.KEYS}
    actual = h.night_arrays(*sleep_edf.load_record(record), adapters, refs)
    expected = sparse.load_pair(folder, replay.load_export(folder)[sid], "B")[0]
    for lead in h.LEADS:
        assert set(actual[lead]) == set(expected[lead])
        for k, x in actual[lead].items():
            if x.dtype.kind == "U":
                np.testing.assert_array_equal(x, expected[lead][k])
            else:
                np.testing.assert_allclose(x, expected[lead][k], atol=1e-6, rtol=1e-5)


@pytest.mark.skipif(os.getenv("HELDOUT_SMOKE") != "1", reason="Full discovery fit in Docker")
def test_discovery_pipeline(tmp_path, monkeypatch):
    # Exercise the real training mount and report writers. Scores here are in-sample.
    def stand_ins(split, protocol):
        folder = h.runio.RUNS_ROOT / json.loads((h.BATCH / "config.json").read_text())["export"]
        aliases = replay.load_export(folder)
        return [sparse.load_pair(folder, aliases[s], "B") for s in sorted(split.discovery)[:6]]

    monkeypatch.setattr(h, "reserved_pairs", stand_ins)
    monkeypatch.setattr(h, "DRAWS", 1)
    monkeypatch.setattr(h.runio, "run_dir", lambda name: tmp_path)
    h.main()
    assert len(pd.read_parquet(tmp_path / "views.parquet")) == 14 * 6 * 4
    assert len(pd.read_csv(tmp_path / "summary.csv")) == 16
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    for name, digest in manifest["artifacts"].items():
        h.checked(tmp_path / name, digest)
