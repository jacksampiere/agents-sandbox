"""Exercise the paid path with a fake SDK, temporary files and no network."""

import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pandas as pd
import pytest

from experiments import batch
from leadshift import replay, runio, sandbox


@pytest.fixture
def harness(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(runio, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(batch, "NAME", "investigation-99")
    folder = tmp_path / batch.EXPORT
    folder.mkdir()
    (folder / "manifest.json").write_text("{}")
    monkeypatch.setattr(replay, "load_export", lambda folder: {})
    monkeypatch.setattr(sandbox, "image_id", lambda: "fake")
    monkeypatch.setattr(batch, "version", lambda package: "test")
    sessions = []
    plan = []

    @contextmanager
    def container(*args, **kwargs):
        yield lambda payload=None, **kwargs: "ready" if payload is None else '"ok"'

    monkeypatch.setattr(sandbox, "container", container)

    def validate(folder, aliases, arm, code, image, path, seed):
        assert seed == 739102
        path.write_text("test")
        if code == "bad":
            raise replay.InvalidSubmission("crash")
        return {key: 1.0 for key in batch.SCORES}

    monkeypatch.setattr(replay, "validate", validate)

    def client(**kwargs):
        calls = []
        sessions.append(calls)

        def create(**request):
            assert len(request["messages"]) == 2 * len(calls) + 1
            prompt = request["messages"][0]["content"]
            assert ("32 turns" if "15-minute" in prompt else "16 turns") in prompt
            choice = request["tool_choice"]
            calls.append(choice)
            name = plan.pop(0) if plan else choice.get("name", "submit")
            if name == "disconnect":
                raise ConnectionError("test")
            code = "bad" if name == "crash" else "fixture"
            args = {"code": code, "report": "test"}
            call = SimpleNamespace(
                type="tool_use",
                name="submit" if name == "crash" else name,
                input=args,
                id="t",
                model_dump=lambda: args,
            )
            usage = {"input_tokens": 100, "output_tokens": 20}
            return SimpleNamespace(
                content=[call],
                model=request["model"],
                stop_reason="tool_use",
                usage=SimpleNamespace(**usage),
                model_dump=lambda mode: {"usage": usage},
            )

        return SimpleNamespace(messages=SimpleNamespace(create=create))

    monkeypatch.setitem(
        sys.modules, "anthropic", SimpleNamespace(Anthropic=client, __version__="test")
    )
    root = batch.run_root(batch.NAME)
    root.mkdir(parents=True)
    return root, batch.configuration(), sessions, plan


def test_batch_resume(harness):
    root, config, sessions, plan = harness
    assert sorted(config["order"]) == [f"{arm}/{i:02}" for arm in "ABC" for i in (1, 2, 3)]
    assert config == batch.configuration()
    assert config["turns"] == 16 and config["budget_usd"] == 1.5
    plan.extend(["crash", "execute_python", "disconnect"])
    with pytest.raises(ConnectionError):
        batch.execute(root, config)
    first, second, *_ = config["order"]
    assert (root / first / "submission.py").exists()
    rows = batch.aggregate(root)
    assert rows[0]["status"] == "agent_failure"
    assert rows[1]["status"] == "infrastructure_failure"
    prior = rows[1]["estimated_usd"] + rows[1]["unconfirmed_usd"]
    assert prior > 0.0006
    with pytest.raises(ValueError, match="configuration"):
        batch.execute(root, {**config, "turns": 17})
    plan.extend(["execute_python"] * 14)
    batch.execute(root, config)
    batch.execute(root, config)
    assert len(sessions) == 10
    assert [c["name"] for c in sessions[2][-2:]] == ["validate", "submit"]
    assert (root / "infrastructure" / second / "attempt-01" / "trace.jsonl").exists()
    assert json.loads((root / second / "manifest.json").read_text())["prior_usd"] == pytest.approx(
        prior
    )
    assert (root / second / "predictions.jsonl").exists()
    rows = batch.aggregate(root)
    assert rows[1]["attempts"] == 2 and rows[1]["input_tokens"] == 1700
    assert rows[1]["execute_python"] == 15 and rows[1]["validate"] == 1
    assert rows[0]["switched"] is None
    summary = pd.read_csv(root / "summary.csv")
    assert summary.complete.sum() == 8
    assert summary.agent_failures.sum() == summary.infrastructure_failures.sum() == 1
    assert summary.perfect_switched.sum() == 8
    assert summary.estimated_usd.sum() == pytest.approx(25 * 0.0006)
    assert len(pd.read_csv(root / "investigations.csv")) == 9


def test_interrupted_and_budget(harness):
    root, config, sessions, _ = harness
    slot = config["order"][0]
    batch.write_json(root / "config.json", config)
    dest = root / slot
    dest.mkdir(parents=True)
    (dest / "trace.jsonl").write_bytes(b'{"elapsed":1,"reserve_usd":1.49}\n{"partial"')
    with pytest.raises(RuntimeError, match="retry budget"):
        batch.execute(root, config)
    assert sessions == [[]]
    assert batch.aggregate(root)[0]["status"] == "infrastructure_budget_limit"
    batch.execute(root, config)
    assert len(sessions) == 9
    assert (root / "infrastructure" / slot / "attempt-01" / "trace.jsonl").exists()


def test_exclude_development(harness):
    root, config, _, _ = harness
    batch.write_json(root / "config.json", config)
    dest = root / config["order"][0]
    dest.mkdir(parents=True)
    batch.write_json(dest / "manifest.json", {"development": True, "status": "complete"})
    with pytest.raises(ValueError, match="Non-experimental"):
        batch.aggregate(root)


def test_docker_failure_retries_without_charging_agent(harness, monkeypatch):
    root, config, sessions, _ = harness
    with monkeypatch.context() as patch:

        def offline(*args, **kwargs):
            raise OSError("Docker is down")

        patch.setattr(sandbox, "container", offline)
        with pytest.raises(OSError):
            batch.execute(root, config)
    assert sessions == [[]]
    assert batch.aggregate(root)[0]["status"] == "infrastructure_failure"
    batch.execute(root, config)
    assert all(row["status"] == "complete" for row in batch.aggregate(root))


def test_archived_batch_never_launches(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runio, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(batch, "NAME", "investigation-01")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    batch.main()
    assert "archived" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())
    assert batch.run_root(batch.NAME) == tmp_path / "phase3/01-sonnet46-16t"
    assert batch.run_root("investigation-02") == tmp_path / "investigation-02"


def test_investigation_01_evidence(tmp_path):
    """Check published summaries without running submissions or touching private data."""
    root = batch.ROOT / "results/investigation-01"
    rows = batch.aggregate(root, output=tmp_path)
    assert len(rows) == 9
    for filename in ("summary.csv", "investigations.csv"):
        assert (root / filename).read_bytes() == (tmp_path / filename).read_bytes()
    for row in rows:
        slot = root / row["slot"]
        assert runio.file_sha256(slot / "submission.py") == row["submission_sha256"]
        predictions = [
            json.loads(line) for line in (slot / "predictions.jsonl").read_text().splitlines()
        ]
        subjects = {p["subject_id"] for p in predictions}
        assert len(subjects) == 16
        assert replay.summarize(predictions, subjects) == {k: row[k] for k in batch.SCORES}


def test_sparse_batch(harness, monkeypatch):
    from leadshift import sparse

    root, _, sessions, plan = harness
    with pytest.raises(ValueError, match="reviewed"):
        batch.configuration(batch.SPARSE_NAME)
    original = json.loads((batch.ROOT / "results/investigation-01/config.json").read_text())
    sha = runio.file_sha256
    monkeypatch.setattr(
        runio,
        "file_sha256",
        lambda p: original["data_sha256"] if p.name == "manifest.json" else sha(p),
    )
    config = batch.configuration(batch.SPARSE_NAME)
    assert sorted(config["order"]) == [f"{arm}/{i:02}" for arm in "AB" for i in range(1, 6)]
    assert config["budget_usd"] == 4 and config["turns"] == 32
    calls = []

    def validate(folder, aliases, arm, code, image, path, seed, *, schedule):
        calls.append(schedule)
        path.write_text("fixture")
        return {**dict.fromkeys(batch.SCORES, 0.8), "baseline_switched": 0.75, "gain": 0.05}

    monkeypatch.setattr(sparse, "validate", validate)
    plan.extend(["execute_python"] * 30)
    batch.execute(root, config)
    batch.execute(root, config)
    assert len(sessions) == 10
    assert calls == [batch.SCHEDULES["validation"]] + [batch.SCHEDULES["final"]] * 10
    assert (pd.read_csv(root / "summary.csv").gain_mean == 0.05).all()
    assert (pd.read_csv(root / "investigations.csv").baseline_switched == 0.75).all()


def test_sparse_saved_replay(harness, monkeypatch):
    from experiments import replay_submission
    from leadshift import sparse

    root, _, _, _ = harness
    source = root / "A/01"
    source.mkdir(parents=True)
    submission = source / "submission.py"
    submission.write_text("test")
    manifest = {
        "status": "complete",
        "export": batch.EXPORT,
        "arm": "A",
        "seed": 41,
        "submission_sha256": runio.file_sha256(submission),
        "image": "fake",
        "data_sha256": runio.file_sha256(runio.RUNS_ROOT / batch.EXPORT / "manifest.json"),
        "runner": runio.file_sha256(sandbox.BOOT / "runner.py"),
        "schedules": batch.SCHEDULES,
        "source_hashes": {
            p.name: runio.file_sha256(p)
            for p in (
                sandbox.BOOT / "fold.py",
                batch.ROOT / "src/leadshift/sparse.py",
                batch.ROOT / "src/leadshift/sandbox.py",
                batch.ROOT / "src/leadshift/replay.py",
            )
        },
    }
    batch.write_json(source / "manifest.json", manifest)
    row = {
        "subject_id": "fixture",
        "view": "FF",
        "treatment_first": False,
        "signed": -1.0,
        "credit": 1.0,
        "draw": 0,
        "starts": [50, 60],
        "empty": False,
        "baseline_signed": 0.5,
        "baseline_credit": 0,
    }
    (source / "predictions.jsonl").write_text(json.dumps(row) + "\n")

    def validate(folder, aliases, arm, code, image, path, seed, *, schedule):
        assert schedule == batch.SCHEDULES["final"]
        path.write_text(json.dumps(row) + "\n")
        return {}

    monkeypatch.setattr(sparse, "validate", validate)
    replay_submission.replay_saved("investigation-99/A/01")
    row["starts"] = [56, 60]
    with pytest.raises(AssertionError):
        replay_submission.replay_saved("investigation-99/A/01")
