"""Host-only discovery replay. No path for reserved evaluation."""

import json
import os
import re
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from leadshift import LEADS, PROJECT_ROOT, contrasts, data, evaluate, runio, sandbox

CONDITIONS = ("control", "intervention")


def discovery():
    split = data.read_split(data.SPLIT_PATH)
    published = json.loads((PROJECT_ROOT / "results/provenance.json").read_text())
    if split.digest != published["split"]["digest"]:
        raise ValueError("Split changed")
    pairs = data.discovery_pairs(*data.current_store(), "spectral", split)
    return split, pairs


def load_export(folder):
    split, _ = discovery()
    manifest = json.loads((folder / "manifest.json").read_text())
    aliases = manifest["subjects"]
    if (
        manifest["split"] != split.digest
        or set(aliases) != set(split.discovery)
        or len(set(aliases.values())) != 16
        or not all(re.fullmatch("[0-9a-f]{12}", s) for s in aliases.values())
    ):
        raise ValueError("Invalid discovery membership")
    expected = {
        f"{group}/{sid}/{c}_{l}.npz"
        for sid in aliases.values()
        for group in ("common", "extra")
        for c in CONDITIONS
        for l in LEADS
    }
    actual = {
        str(p.relative_to(folder))
        for group in ("common", "extra")
        for p in (folder / group).rglob("*")
        if not (
            p.is_dir()
            and p.name in aliases.values()
            and p.parent == folder / group
            and not p.is_symlink()
        )
    }
    if expected != actual or expected != set(manifest["files"]):
        raise ValueError("Invalid export contents")
    for k in expected:
        if (folder / k).resolve() != folder / k or runio.file_sha256(folder / k) != manifest[
            "files"
        ][k]:
            raise ValueError("Unexpected export file")
    return aliases


@contextmanager
def training(folder, aliases, fold, arm):
    with tempfile.TemporaryDirectory(dir=runio.RUNS_ROOT) as temp:
        dest = Path(temp)
        for group in ("common",) if arm == "A" else ("common", "extra"):
            for alias in sorted(aliases[s] for s in fold.train):
                d = dest / group / alias
                d.mkdir(parents=True)
                for c in CONDITIONS:
                    for l in LEADS:
                        file = d / f"{c}_{l}.npz"
                        os.link(folder / group / alias / file.name, file)
        yield dest


def payload(folder, alias, view, arm):
    chunks = []
    header = []
    for cond, l in (
        (view.treatment_first, view.first_lead),
        (not view.treatment_first, view.second_lead),
    ):
        name = f"{CONDITIONS[int(cond)]}_{l}.npz"
        parts = [
            (folder / g / alias / name).read_bytes()
            for g in (("common",) if arm == "A" else ("common", "extra"))
        ]
        header.append([l, list(map(len, parts))])
        chunks.extend(parts)
    return (json.dumps(header) + "\n").encode() + b"".join(chunks)


def score(raw, first):
    value = json.loads(raw)
    if type(value) not in (int, float) or not np.isfinite(float(value)):
        raise ValueError("Expected one finite number")
    choice = "tie" if abs(value) <= evaluate.TIE_TOL else "first" if value > 0 else "second"
    return value, evaluate.credit(evaluate.PairScore(value, choice), first)


class InvalidSubmission(ValueError):
    """Submission execution failed inside a running container."""


def compare(image, train, arm, code, pair, first):
    with sandbox.container(image, train, arm) as exchange:
        try:
            if exchange((json.dumps(code) + "\n").encode()) != "ready":
                raise ValueError("Fit failed")
            return score(exchange(pair), first)
        except (ValueError, RuntimeError, TimeoutError, BrokenPipeError) as exc:
            raise InvalidSubmission(str(exc)) from exc


def validate(folder, aliases, arm, code, image, output, seed, reference=False):
    if not isinstance(code, str) or len(code.encode()) > 32000:
        raise ValueError("Invalid source size")
    split, pairs = discovery()
    rng = np.random.default_rng(seed)
    rows = []
    with output.open("x") as stream:
        for fold in contrasts.loso_folds(pairs.subjects):
            with training(folder, aliases, fold, arm) as train:
                for view in evaluate.make_views(pairs.subject(fold.test), rng):
                    start = time.monotonic()
                    pair = payload(folder, aliases[fold.test], view, arm)
                    try:
                        value, credit = compare(image, train, arm, code, pair, view.treatment_first)
                    except Exception as exc:
                        print(
                            json.dumps(
                                {"failure": type(exc).__name__, "elapsed": time.monotonic() - start}
                            ),
                            file=stream,
                            flush=True,
                        )
                        raise
                    row = {
                        "subject_id": fold.test,
                        "view": view.name,
                        "treatment_first": view.treatment_first,
                        "signed": value,
                        "credit": credit,
                        "seconds": time.monotonic() - start,
                    }
                    rows.append(row)
                    print(json.dumps(row), file=stream, flush=True)
                    if reference and len(rows) == 1:
                        reverse = payload(folder, aliases[fold.test], view.swapped(), arm)
                        other, award = compare(
                            image, train, arm, code, reverse, not view.treatment_first
                        )
                        np.testing.assert_allclose(other, -value, atol=1e-12)
                        if award != credit:
                            raise ValueError("Reversal failed")
    return summarize(rows, split.discovery)


def summarize(rows, subjects):
    scores = {(r["subject_id"], r["view"]): r["credit"] for r in rows}
    if len(scores) != len(rows) or set(scores) != {
        (s, v) for s in subjects for v in evaluate.VIEWS
    }:
        raise ValueError("Incomplete evaluation")

    def mean(views):
        return float(np.mean([np.mean([scores[s, v] for v in views]) for s in subjects]))

    return {
        "switched": mean(("FP", "PF")),
        "matched": mean(("FF", "PP")),
        "intervention_on_P": mean(["FP"]),
        "intervention_on_F": mean(["PF"]),
    }
