import json
import os

import numpy as np
import pytest

from leadshift import contrasts, evaluate, replay, runio, sandbox
from sandbox import geometry


def test_credit():
    for raw in ["0", "1e-12", "-1e-12"]:
        assert replay.score(raw, True)[1] == 0.5
    assert replay.score("2", True)[1] == replay.score("-2", False)[1] == 1
    for raw in ["true", "NaN", "Infinity", "[]", '"1"', "1 2"]:
        with pytest.raises(ValueError):
            replay.score(raw, True)


def test_complete():
    rows = [{"subject_id": "x", "view": v, "credit": float(v == "FP")} for v in evaluate.VIEWS]
    assert replay.summarize(rows, ["x"])["switched"] == 0.5
    for incomplete in [rows[:-1], rows + rows[:1]]:
        with pytest.raises(ValueError):
            replay.summarize(incomplete, ["x"])


def test_geometry():
    a, b = np.array([1.0, 3]), np.array([2.0, 0])
    x = np.stack([a, b])
    np.testing.assert_allclose(geometry.paired_mean_difference(x, x * 2), -x.mean(0))
    assert geometry.cosine(a, b) == pytest.approx(contrasts.cosine(a, b)[0])
    assert np.isnan(geometry.cosine(a, b * 0))
    for direction in [b, b * 0]:
        along, residual = geometry.decompose(x, direction)
        np.testing.assert_allclose(residual, contrasts.project_out(x, direction)[0])
        np.testing.assert_allclose(along + residual, x)


@pytest.mark.skipif(
    os.getenv("PILOT_DOCKER") != "1", reason="Requires Docker and local discovery export"
)
def test_boundaries():
    folder = max(p.parent for p in runio.RUNS_ROOT.glob("*-discovery/manifest.json"))
    aliases = replay.load_export(folder)
    image = sandbox.image_id()
    for arm in "ABC":
        with sandbox.container(image, folder, arm, work=True) as exchange:
            assert exchange() == "ready"

            def execute(code, send=exchange):
                return json.loads(send((json.dumps(code) + "\n").encode(), limit=50000))

            result = execute("""import os, pathlib
p=pathlib.Path
assert os.getuid()!=0 and 'ANTHROPIC_API_KEY' not in os.environ
assert not any(p(f).exists() for f in ['/var/run/docker.sock','/data/manifest.json','/tmp/check','/repo'])
assert len(p('/proc/net/route').read_text().splitlines())==1
import socket, errno
with socket.socket() as sock:
    sock.settimeout(1)
    assert sock.connect_ex(('192.0.2.1',443))==errno.ENETUNREACH
assert not os.access('/data/common',os.W_OK)
p('/tmp/check').touch()
print(len(subjects),'z1' in subjects[0]['control']['F'],p('/geometry.py').exists())""")
            assert result.strip() == f"16 {arm != 'A'} {arm == 'C'}"
            if arm == "C":
                assert execute("import geometry; print(geometry.cosine([1],[1]))").strip() == "1.0"
            assert "ZeroDivisionError" in execute("1/0")
            assert execute('print("x"*5000)').endswith("[truncated]")
    _, pairs = replay.discovery()
    fold = contrasts.loso_folds(pairs.subjects)[0]
    view = evaluate.make_views(pairs.subject(fold.test), np.random.default_rng(42))[2]
    with replay.training(folder, aliases, fold, "B") as train:
        assert len(list((train / "common").iterdir())) == 15
        assert not (train / "common" / aliases[fold.test]).exists()
        payload = replay.payload(folder, aliases[fold.test], view, "B")
        probe = """from pathlib import Path
def fit(training_subjects):
    assert len(training_subjects)==15 and not Path('/geometry.py').exists()
    assert not Path('/tmp/marker').exists()
    Path('/tmp/marker').touch()
def predict(state,a,b):
    for night in (a,b):
        assert set(night)==set('lead eeg stage epoch hz psd bands z1 z2'.split())
    return 0"""
        for _ in range(2):
            assert replay.compare(image, train, "B", probe, payload, True) == (0, 0.5)
        with pytest.raises(TimeoutError), sandbox.container(image, train, "A") as exchange:
            exchange(timeout=0.25)


@pytest.mark.skipif(os.getenv("PILOT_DOCKER") != "1", reason="Requires local discovery export")
def test_export_parity():
    from leadshift import data, extract, features

    folder = max(p.parent for p in runio.RUNS_ROOT.glob("*-discovery/manifest.json"))
    aliases = replay.load_export(folder)
    split, spectral = replay.discovery()
    encoders = [data.discovery_pairs(*data.current_store(), r, split) for r in extract.ENCODERS]
    for sid, alias in aliases.items():
        for i, condition in enumerate(replay.CONDITIONS):
            for j, lead in enumerate("FP"):
                name = f"{condition}_{lead}.npz"
                with (
                    np.load(folder / "common" / alias / name) as common,
                    np.load(folder / "extra" / alias / name) as extra,
                ):
                    assert set(common.files) == {"eeg", "hz", "bands", "stage", "epoch", "psd"}
                    assert set(extra.files) == {"z1", "z2"}
                    n = len(common["epoch"])
                    assert common["eeg"].shape == (n, 3000)
                    assert common["psd"].shape == (n, 201)
                    if j == 0:
                        epoch, stage = common["epoch"], common["stage"]
                    else:
                        np.testing.assert_array_equal(epoch, common["epoch"])
                        np.testing.assert_array_equal(stage, common["stage"])
                    hz, power = common["hz"], common["psd"]
                    for k, (low, high) in enumerate(features.BANDS_HZ):
                        mask = (hz >= low) & (hz < high)
                        band = np.trapezoid(power[:, mask], hz[mask], axis=-1)
                        np.testing.assert_allclose(
                            np.log(np.maximum(band, features.POWER_FLOOR)), common["bands"][:, k]
                        )
                    np.testing.assert_allclose(
                        common["bands"].mean(0), spectral.subject(sid)[i, j], rtol=1e-5, atol=1e-6
                    )
                    for k, ref in enumerate(encoders, 1):
                        a = extra[f"z{k}"]
                        assert a.shape == (n, 200)
                        np.testing.assert_allclose(
                            a.mean(0, dtype=float), ref.subject(sid)[i, j], rtol=1e-5, atol=1e-6
                        )
