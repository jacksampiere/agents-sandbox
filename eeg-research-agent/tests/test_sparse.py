"""Exercise sparse replay without model calls or importing submitted code."""

import io
import json
import os
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import batch, investigate
from leadshift import contrasts, evaluate, replay, runio, sparse


def unpack(wire):
    f = io.BytesIO(wire)
    records = []
    for lead, (n,) in json.loads(f.readline()):
        with np.load(io.BytesIO(f.read(n))) as arrays:
            records.append({"lead": lead, **arrays})
    assert not f.read()
    return records


def test_sparse_schedule(tmp_path, monkeypatch):
    subjects = ("x", "y")
    aliases = {s: s for s in subjects}
    pairs = contrasts.PairedSet(subjects, np.zeros((2, 2, 2, 1)))
    monkeypatch.setattr(replay, "discovery", lambda: (SimpleNamespace(discovery=subjects), pairs))
    monkeypatch.setattr(runio, "RUNS_ROOT", tmp_path)
    for s in subjects:
        for group in ("common", "extra"):
            (tmp_path / group / s).mkdir(parents=True)
        for c, cond in enumerate(replay.CONDITIONS):
            epochs = np.r_[0:50, 55 : 175 + c * 20]
            for lead in "FP":
                name = f"{cond}_{lead}.npz"
                bands = np.zeros((len(epochs), 5))
                bands[:, 3] = c
                np.savez(
                    tmp_path / "common" / s / name,
                    epoch=epochs,
                    eeg=epochs,
                    stage=np.repeat("N2", len(epochs)),
                    hz=np.arange(201),
                    bands=bands,
                    psd=epochs,
                )
                np.savez(tmp_path / "extra" / s / name, z1=epochs, z2=epochs)
    pair = sparse.load_pair(tmp_path, "x", "B")
    assert sparse.starts(pair, 0.5) == [73, 83]
    assert sparse.window(pair, [200, 45]) is None
    records = sparse.window(pair, [45, 45])
    view = evaluate.make_views(pairs.x[0], np.random.default_rng(0))[2]
    wire, margin = sparse.payload(records, view)
    a, b = unpack(wire)
    assert [a["lead"], b["lead"]] == [view.first_lead, view.second_lead]
    assert len(a["hz"]) == 201
    np.testing.assert_array_equal(a["epoch"], np.r_[0:5, 10:30])
    np.testing.assert_array_equal(a["z1"], a["epoch"] + 45)
    assert sparse.payload(records, view.swapped())[1] == -margin

    def compare(image, train, arm, code, wire, first):
        assert len(list((train / "common").iterdir())) == 1
        assert (train / "extra").exists() == (arm == "B")
        a, b = unpack(wire)
        for rec in (a, b):
            assert ("z1" in rec) == (arm == "B")
            assert rec["epoch"].max() < 30
        return replay.score(str(float(a["bands"][0, 3] - b["bands"][0, 3])), first)

    @contextmanager
    def fixture(image, train, arm, code):
        yield lambda wire, first: compare(image, train, arm, code, wire, first)

    monkeypatch.setattr(sparse, "fitted", fixture)
    for arm in "AB":
        path = tmp_path / arm
        result = sparse.validate(
            tmp_path, aliases, arm, "fixture", "fake", path, 41, schedule={"draws": 3, "seed": 8}
        )
        assert result["baseline_switched"] == result["switched"] == 1
        assert result["gain"] == 0
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == 24
        assert len({tuple(r["view"] for r in rows[i : i + 4]) for i in range(0, 24, 4)}) > 1
        for row in rows:
            del row["seconds"]
        if arm == "A":
            expected = rows
        else:
            assert rows == expected
    # Entirely missing test windows must never reach a scorer or change the denominator.
    monkeypatch.setattr(sparse, "window", lambda *args: None)
    missing = sparse.validate(
        tmp_path,
        aliases,
        "A",
        "fixture",
        "fake",
        tmp_path / "empty",
        41,
        schedule={"draws": 3, "seed": 8},
    )
    assert missing["switched"] == missing["baseline_switched"] == missing["matched"] == 0.5
    assert missing["gain"] == 0
    with pytest.raises(ValueError, match="Incomplete"):
        sparse.summarize(rows[:-1], subjects, 3)


def test_prompts():
    original = json.loads((batch.ROOT / "results/investigation-01/config.json").read_text())
    for arm in "ABC":
        assert investigate.brief(arm, 16) == original["prompts"][arm]
    a, b = [investigate.brief(arm, batch.SPARSE_TURNS, batch.SCHEDULES) for arm in "AB"]
    assert a == b.replace(
        " z1 and z2 each hold (n,200) frozen pretrained EEG embeddings computed separately for each lead.",
        "",
    )
    findings = (batch.ROOT / "docs/04-investigation-02.md").read_text()
    assert (
        "\n".join("> " + line if line else ">" for line in investigate.SPARSE_BRIEF.splitlines())
        in findings
    )
    assert "75%" in a and "15-minute" in a
    assert not any(word in b.lower() for word in ["cbramod", "labram", "temazepam", "geometry"])
    with pytest.raises(ValueError):
        investigate.brief("C", 20, batch.SCHEDULES)


@pytest.mark.skipif(os.getenv("PILOT_DOCKER") != "1", reason="Local discovery and Docker")
def test_isolated_sparse_prediction():
    config = batch.configuration(batch.SPARSE_NAME)
    folder = runio.RUNS_ROOT / config["export"]
    aliases = replay.load_export(folder)
    _, pairs = replay.discovery()
    fold = contrasts.loso_folds(pairs.subjects)[0]
    view = evaluate.make_views(pairs.subject(fold.test), np.random.default_rng(12))[2]
    for arm in "AB":
        pair = sparse.load_pair(folder, aliases[fold.test], arm)
        records = sparse.window(pair, sparse.starts(pair, 0.5))
        code = f"""import scipy.signal
import pandas as pd
import numpy as np
def fit(training_subjects):
    assert len(training_subjects)==15
    assert all(len(s['control']['F']['epoch'])>30 for s in training_subjects)
    return [np.arange(43)]
def predict(state,a,b):
    import os
    assert state.pop()[-1]==42
    assert not os.path.exists("/geometry.py")
    assert not os.path.exists("/data/manifest.json")
    assert pd.Series([1,2]).sum()==3
    assert len(scipy.signal.windows.hann(4))==4
    for attempt in (lambda: open("/tmp/share","w"),lambda: open("/proc/1/fd/0"),lambda: open("/proc/1/mem","rb"), lambda: os.read(0,1),lambda: os.fork()):
        try:
            attempt()
        except OSError:
            continue
        raise AssertionError("shared access")
    for r in (a,b):
        assert ('z1' in r)=={arm == "B"}
        assert 0<=min(r['epoch'])<=max(r['epoch'])<30
        assert len(r['hz'])==201
    def q(r):
        v=r['bands'].mean(axis=0)
        return v[3]-v[1]
    return q(a)-q(b)"""
        with (
            replay.training(folder, aliases, fold, arm) as train,
            sparse.fitted(config["image"], train, arm, code) as predict,
        ):
            for v in (view, view.swapped(), view):
                wire, baseline = sparse.payload(records, v)
                actual = predict(wire, v.treatment_first)
                assert actual == pytest.approx(
                    replay.score(json.dumps(baseline), v.treatment_first)
                )


@pytest.mark.skipif(os.getenv("PILOT_DOCKER") != "1", reason="Local Docker")
@pytest.mark.parametrize(
    "statement",
    [
        "return float('nan')",
        "print(17,file=sys.__stdout__,flush=True); raise ValueError('bad worker')",
    ],
)
def test_failed_worker_is_not_scored(tmp_path, monkeypatch, statement):
    from leadshift import sandbox

    (tmp_path / "common").mkdir()
    monkeypatch.setattr(runio, "RUNS_ROOT", tmp_path)
    code = "import sys\ndef fit(train):return None\ndef predict(state,a,b):" + statement
    buf = io.BytesIO()
    np.savez(buf, bands=np.zeros((1, 5)))
    rec = buf.getvalue(), 0
    view = evaluate.make_views(np.zeros((2, 2, 1)), np.random.default_rng(0))[0]
    wire, _ = sparse.payload({(0, "F"): rec, (1, "F"): rec}, view)
    with (
        pytest.raises(replay.InvalidSubmission),
        sparse.fitted(sandbox.image_id(), tmp_path, "A", code) as predict,
    ):
        predict(wire, True)

    (log,) = tmp_path.glob("worker-*.log")
    assert ("finite worker result" if "nan" in statement else "bad worker") in log.read_text()


@pytest.mark.skipif(os.getenv("PILOT_DOCKER") != "1", reason="Local Docker")
def test_worker_seeds_and_output(tmp_path, monkeypatch):
    import random

    from leadshift import sandbox

    (tmp_path / "common").mkdir()
    monkeypatch.setattr(runio, "RUNS_ROOT", tmp_path)
    code = """import random, numpy as np, sys
x=random.random()+np.random.random()
def fit(train):
    return x
def predict(state,a,b):
    print(17,file=sys.__stdout__,flush=True)
    return state+2*x"""
    expected = 3 * (random.Random(123).random() + np.random.RandomState(123).random_sample())
    image = sandbox.image_id()
    for _ in range(2):
        with sparse.fitted(image, tmp_path, "A", code) as predict:
            for _ in range(3):
                assert predict(b'[["F", []], ["P", []]]\n', True) == (expected, 1)
    assert not list(tmp_path.glob("worker-*.log"))


@pytest.mark.skipif(os.getenv("PILOT_DOCKER") != "1", reason="Local Docker")
def test_setup_vs_submission(tmp_path, monkeypatch):
    from leadshift import sandbox

    monkeypatch.setattr(runio, "RUNS_ROOT", tmp_path)
    image = sandbox.image_id()
    (tmp_path / "common").mkdir()
    code = """import sys
def fit(train):
    print("x"*90000,file=sys.stderr)
    raise ValueError("private failure")"""
    with (
        pytest.raises(replay.InvalidSubmission, match="Fit failed") as error,
        sparse.fitted(image, tmp_path, "A", code),
    ):
        pytest.fail("Bad fit was accepted")
    (log,) = tmp_path.glob("worker-*.log")
    assert log.stat().st_size <= 4608 and log.stat().st_mode & 0o077 == 0
    assert "private failure" in log.read_text() and "private failure" not in str(error.value)
    # Incomplete training fixture fails inside trusted loading, before fit.
    (tmp_path / "common" / "missing").mkdir()
    with pytest.raises(OSError, match="setup failure"), sparse.fitted(image, tmp_path, "A", code):
        pytest.fail("Broken training mount was accepted")
