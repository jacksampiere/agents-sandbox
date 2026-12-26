"""Investigation 02. Host-side sampling, blinded payloads and paired discovery scores."""

import io
import json
import time
from contextlib import contextmanager

import numpy as np

from leadshift import LEADS, contrasts, evaluate, replay, sandbox

# Keep the eligible center range of the nested duration study (30 minutes at each end).
RADIUS = 15  # half of a 15-minute interval in 30-second bins
MARGIN = 60


def load_pair(folder, alias, arm):
    if arm not in ("A", "B"):
        raise ValueError("Expected conventional or embedding access")
    pair = []
    for condition in replay.CONDITIONS:
        night = {}
        for lead in LEADS:
            name = f"{condition}_{lead}.npz"
            with np.load(folder / "common" / alias / name) as f:
                rec = {k: f[k] for k in ("eeg", "epoch", "stage", "bands", "hz", "psd")}
            if arm == "B":
                with np.load(folder / "extra" / alias / name) as f:
                    rec.update(z1=f["z1"], z2=f["z2"])
            epoch = rec["epoch"]
            if epoch[0] != 0 or (np.diff(epoch) <= 0).any() or epoch[-1] + 1 < 2 * MARGIN:
                raise ValueError("Invalid night timeline")
            if any(len(x) != len(epoch) for k, x in rec.items() if k != "hz"):
                raise ValueError("Inconsistent epoch count")
            night[lead] = rec
        for k in ("epoch", "stage"):
            np.testing.assert_array_equal(night["F"][k], night["P"][k])
        pair.append(night)
    return pair


def starts(pair, location):
    result = []
    for night in pair:
        span = int(night["F"]["epoch"][-1]) + 1
        center = MARGIN + int(location * (span - 2 * MARGIN + 1))
        result.append(center - RADIUS)
    return result


def window(pair, bounds):
    """Return wire-ready arrays and reference scores. Never transmit the full-night index."""
    records = {}
    for i, (night, start) in enumerate(zip(pair, bounds, strict=True)):
        lo, hi = night["F"]["epoch"].searchsorted([start, start + 2 * RADIUS])
        if lo == hi:
            return None
        for lead, rec in night.items():
            arrays = {k: x if k == "hz" else x[lo:hi] for k, x in rec.items()}
            arrays["epoch"] = arrays["epoch"] - start
            bands = arrays["bands"].mean(axis=0, dtype=float)
            buf = io.BytesIO()
            np.savez(buf, **arrays)
            records[i, lead] = (buf.getvalue(), float(bands[3] - bands[1]))
    return records


def payload(records, view):
    first = int(view.treatment_first)
    a, x = records[first, view.first_lead]
    b, y = records[1 - first, view.second_lead]
    header = [[view.first_lead, [len(a)]], [view.second_lead, [len(b)]]]
    return (json.dumps(header) + "\n").encode() + a + b, x - y


def summarize(rows, subjects, draws):
    by_draw = [[] for _ in range(draws)]
    for row in rows:
        by_draw[row["draw"]].append(row)
    # Every subject contributes every view on every draw, including empty comparisons.
    scores = [replay.summarize(group, subjects) for group in by_draw]
    means = {key: float(np.mean([s[key] for s in scores])) for key in scores[0]}
    baseline = [
        replay.summarize([dict(r, credit=r["baseline_credit"]) for r in group], subjects)[
            "switched"
        ]
        for group in by_draw
    ]
    means["baseline_switched"] = float(np.mean(baseline))
    means["gain"] = float(np.mean([s["switched"] - b for s, b in zip(scores, baseline)]))
    return means


@contextmanager
def fitted(image, train, arm, code):
    errors = (ValueError, RuntimeError, TimeoutError, BrokenPipeError)
    with sandbox.container(image, train, arm, fold=True) as exchange:
        try:
            if exchange((json.dumps(code) + "\n").encode()) != "ready":
                raise ValueError("Fit failed")
        except errors as exc:
            raise replay.InvalidSubmission("Fit failed") from exc

        def predict(wire, first):
            try:
                return replay.score(exchange(wire), first)
            except errors as exc:
                raise replay.InvalidSubmission("Prediction failed") from exc

        yield predict


def validate(folder, aliases, arm, code, image, output, seed, *, schedule):
    if not isinstance(code, str) or len(code.encode()) > 32000:
        raise ValueError("Invalid source size")
    split, pairs = replay.discovery()
    draws = schedule["draws"]
    rng = np.random.default_rng(schedule["seed"])
    order = np.random.default_rng([seed, schedule["seed"]])
    rows = []
    with output.open("x") as stream:
        for fold in contrasts.loso_folds(pairs.subjects):
            pair = load_pair(folder, aliases[fold.test], arm)
            locations = (rng.permutation(draws) + rng.random(draws)) / draws
            with (
                replay.training(folder, aliases, fold, arm) as train,
                fitted(image, train, arm, code) as predict,
            ):
                for draw, u in enumerate(locations):
                    bounds = starts(pair, u)
                    records = window(pair, bounds)
                    # A predictable worker sequence could identify FP vs PF by process order.
                    views = list(evaluate.make_views(pairs.subject(fold.test), order))
                    order.shuffle(views)
                    for view in views:
                        start = time.monotonic()
                        row = {
                            "subject_id": fold.test,
                            "draw": draw,
                            "starts": bounds,
                            "view": view.name,
                            "treatment_first": view.treatment_first,
                            "empty": records is None,
                        }
                        value = baseline = None
                        credit = reference = 0.5
                        if records is not None:
                            wire, baseline = payload(records, view)
                            _, reference = replay.score(json.dumps(baseline), view.treatment_first)
                            try:
                                value, credit = predict(wire, view.treatment_first)
                            except Exception as exc:
                                print(
                                    json.dumps(dict(row, failure=type(exc).__name__)),
                                    file=stream,
                                    flush=True,
                                )
                                raise
                        row.update(
                            signed=value,
                            credit=credit,
                            baseline_signed=baseline,
                            baseline_credit=reference,
                            seconds=time.monotonic() - start,
                        )
                        rows.append(row)
                        print(json.dumps(row), file=stream, flush=True)
    return summarize(rows, split.discovery, draws)
