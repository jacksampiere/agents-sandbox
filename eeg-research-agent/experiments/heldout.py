"""One final, private evaluation. Only main opens the reserved recordings."""

import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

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
    sandbox,
    sparse,
)

BATCH = runio.RUNS_ROOT / "investigation-02"
CONFIG_HASH = "7d1f46cfbd69a0355899110cb3832af11e506e63e500d76d8e5195d6695412ed"
TABLE_HASH = "fa6e5cf7607f6a709df23b2cb453dbb38027b15620b3f76cf7ee3d00acb27a14"
SLOTS = tuple(f"{arm}/{i:02}" for arm in "AB" for i in range(1, 6))
LEADERS = ("A/04", "B/04")
BASE = "sigma_theta"
KEYS = {"spectral": "bands", "labram": "z1", "cbramod": "z2"}
DRAWS = 100
SEED = 20263
PRESENTATION = 739102
RUN = "heldout"


def checked(path, digest):
    if runio.file_sha256(path) != digest:
        raise ValueError(f"Changed input: {path.name}")


def preflight():
    """Verify the locked discovery evidence, image and code before opening any test data."""
    checked(BATCH / "config.json", CONFIG_HASH)
    checked(BATCH / "investigations.csv", TABLE_HASH)
    config = json.loads((BATCH / "config.json").read_text())
    for name, digest in config["sources"].items():
        checked(PROJECT_ROOT / name, digest)
    table = pd.read_csv(BATCH / "investigations.csv").set_index("slot")
    if sorted(table.index) != list(SLOTS) or not table.status.eq("complete").all():
        raise ValueError("Incomplete Investigation 02")
    codes = {}
    for slot in SLOTS:
        source = BATCH / slot / "submission.py"
        checked(source, table.loc[slot, "submission_sha256"])
        codes[slot] = source.read_text()
    folder = runio.RUNS_ROOT / config["export"]
    checked(folder / "manifest.json", config["data_sha256"])
    export = json.loads((folder / "manifest.json").read_text())
    replay.load_export(folder)
    split = data.read_split(data.SPLIT_PATH)
    image = sandbox.image_id()
    if image != config["image"] or len(split.reserved) != 6 or len(split.discovery) != 16:
        raise ValueError("Unexpected image or study size")
    protocol = {
        "split": split.digest,
        "config": CONFIG_HASH,
        "table": TABLE_HASH,
        "image": image,
        "submissions": table.submission_sha256.to_dict(),
        "leaders": list(LEADERS),
        "baselines": [BASE, *KEYS],
        "training": "16 discovery subjects, full nights",
        "primary": "mean switched accuracy per subject, then per submission, B minus A",
        "minutes": 15,
        "draws": DRAWS,
        "window_seed": SEED,
        "presentation_seed": PRESENTATION,
        "empty_credit": 0.5,
        "tie_tolerance": evaluate.TIE_TOL,
        "export": config["data_sha256"],
        "inputs": export["inputs"],
        "evaluator": runio.file_sha256(Path(__file__)),
        "sibling": runio.sibling_commit(extract.SIBLING_ROOT),
        "weights": export["weights"],
        "preprocessing": export["preprocessing"],
    }
    return protocol, split, folder, codes


def freeze(out, protocol):
    path = out / "protocol.json"
    if (out / "manifest.json").exists():
        raise RuntimeError("Held-out evaluation already complete")
    if path.exists():
        if json.loads(path.read_text()) != protocol:
            raise ValueError("Frozen protocol differs from current inputs")
    else:
        with path.open("x") as stream:
            json.dump(protocol, stream, indent=2, sort_keys=True)


def night_arrays(x, index, fs, adapters, reference):
    """Reproduce export_discovery's shared mask and check all six stored night means."""
    if fs != 100 or x.shape[1:] != (2, 3000):
        raise ValueError("Unexpected recording format")
    stage = index.sleep_stage.to_numpy(dtype="U4")
    values = {(m, l): extract.lead_features(x, l, m, adapters, fs) for m in KEYS for l in LEADS}
    mask = features.eligible_mask(stage)
    for a in values.values():
        mask &= features.finite_mask(a)
    epoch = np.array([int(e.rsplit("-E", 1)[1]) for e in index.epoch_id])[mask]
    if (
        not len(epoch)
        or epoch[-1] - epoch[0] + 1 < 2 * sparse.MARGIN
        or (np.diff(epoch) <= 0).any()
        or not set(stage[mask]) <= set(features.SLEEP_STAGES)
    ):
        raise ValueError("Invalid sleep timeline")
    night = {}
    for j, l in enumerate(LEADS):
        signal = x[mask, j]
        n = round(fs * features.WELCH_WINDOW_S)
        hz, psd = welch(
            signal.astype(float),
            fs=fs,
            window="hann",
            nperseg=n,
            noverlap=round(n * features.WELCH_OVERLAP),
            detrend="constant",
        )
        if not np.isfinite(psd).all():
            raise ValueError("Invalid spectrum")
        rec = {"eeg": signal, "stage": stage[mask], "epoch": epoch - epoch[0], "hz": hz, "psd": psd}
        for m, key in KEYS.items():
            if not np.allclose(
                features.pool_night(values[m, l], mask), reference[m][j], rtol=1e-5, atol=1e-6
            ):
                raise ValueError("Full-night regression failed")
            rec[key] = values[m, l][mask]
        night[l] = rec
    return night


def reserved_pairs(split, protocol):
    from eeg_explorer import sleep_edf

    root, key = data.current_store()
    for p in [key, data.SPLIT_PATH, *root.glob("*/*.parquet")]:
        checked(p, protocol["inputs"][str(p.relative_to(PROJECT_ROOT))])
    extract.assert_lead_channel_order()
    adapters = extract.load_adapters()
    if (
        extract.encoder_weight_hashes(adapters) != protocol["weights"]
        or extract.preprocessing_facts() != protocol["preprocessing"]
    ):
        raise ValueError("Extraction settings differ from discovery")
    refs = {
        m: contrasts.paired_set(*features.read_paired_frame(root, m, key, subjects=split.reserved))
        for m in KEYS
    }
    labels = (
        features.read_condition_key(key, subjects=split.reserved)
        .set_index(["subject_id", "night"])
        .condition
    )
    records = {}
    for rec in sleep_edf.find_records(extract.DATA_ROOT):
        if rec.subject_id in split.reserved:
            label = labels.loc[(rec.subject_id, rec.night)]
            if (rec.subject_id, label) in records:
                raise ValueError("Duplicate recording")
            records[rec.subject_id, label] = rec
    pairs = []
    for sid in split.reserved:
        pair = []
        for i, label in enumerate(contrasts.CONDITIONS):
            reference = {m: v.subject(sid)[i] for m, v in refs.items()}
            pair.append(
                night_arrays(*sleep_edf.load_record(records[sid, label]), adapters, reference)
            )
        pairs.append(pair)
    return pairs


def fit_fixed(train):
    std = contrasts.fit_standardizer(train.observations())
    shift, direction = contrasts.fit_shifts(std.apply(train.x))
    return std, shift, direction


def fixed_score(records, view, fit):
    std, shift, direction = fit
    first = int(view.treatment_first)
    return evaluate.score_pair(
        std.apply(records[first, view.first_lead]),
        view.first_lead,
        std.apply(records[1 - first, view.second_lead]),
        view.second_lead,
        direction,
        shift,
    )


def schedule(pairs, draws):
    rng = np.random.default_rng(SEED)
    order = np.random.default_rng([PRESENTATION, SEED])
    # Use dummy vectors solely for the blinded order. No test vectors enter fitting.
    dummy = np.zeros((2, 2, 1))
    for subject, pair in enumerate(pairs, 1):
        for draw, u in enumerate((rng.permutation(draws) + rng.random(draws)) / draws):
            views = list(evaluate.make_views(dummy, order))
            order.shuffle(views)
            yield subject, draw, sparse.starts(pair, u), views


def score(pairs, plan, fits, codes, folder, image):
    rows = []
    for method in [BASE, *fits, *codes]:
        print("Scoring", method, flush=True)
        if method in codes:
            with sparse.fitted(image, folder, method[0], codes[method]) as predict:
                rows.extend(score_method(pairs, plan, method, predict=predict))
        else:
            rows.extend(score_method(pairs, plan, method, fit=fits.get(method)))
    return pd.DataFrame(rows)


def score_method(pairs, plan, method, *, fit=None, predict=None):
    for subject, draw, bounds, views in plan:
        pair = pairs[subject - 1]
        if predict:
            if method.startswith("A/"):
                pair = [
                    {
                        l: {k: a for k, a in rec.items() if k not in ("z1", "z2")}
                        for l, rec in night.items()
                    }
                    for night in pair
                ]
            records = sparse.window(pair, bounds)
        else:
            records = {}
            for i, (night, start) in enumerate(zip(pair, bounds, strict=True)):
                lo, hi = night["F"]["epoch"].searchsorted([start, start + 2 * sparse.RADIUS])
                if lo == hi:
                    records = None
                    break
                for l in LEADS:
                    v = night[l][KEYS.get(method, "bands")][lo:hi].mean(axis=0, dtype=float)
                    records[i, l] = float(v[3] - v[1]) if method == BASE else v
        for view in views:
            first = view.treatment_first
            if records is None:
                value, credit = None, 0.5
            elif predict:
                wire, _ = sparse.payload(records, view)
                value, credit = predict(wire, first)
            elif method == BASE:
                value = (
                    records[int(first), view.first_lead] - records[1 - int(first), view.second_lead]
                )
                _, credit = replay.score(json.dumps(value), first)
            else:
                result = fixed_score(records, view, fit)
                value, credit = result.signed, evaluate.credit(result, first)
            if records is not None and not np.isfinite(value):
                raise ValueError("Nonfinite margin")
            yield {
                "method": method,
                "subject": subject,
                "draw": draw,
                "view": view.name,
                "start0": bounds[0],
                "start1": bounds[1],
                "treatment_first": first,
                "empty": records is None,
                "signed": value,
                "credit": credit,
            }


def reports(rows, n_subjects, draws):
    expected = pd.MultiIndex.from_product(
        [[BASE, *KEYS, *SLOTS], range(1, n_subjects + 1), range(draws), evaluate.VIEWS],
        names=["method", "subject", "draw", "view"],
    )
    actual = rows.set_index(expected.names)
    if not actual.index.is_unique or not actual.index.sort_values().equals(expected.sort_values()):
        raise ValueError("Incomplete or duplicate scores")
    if (
        not rows.credit.isin([0, 0.5, 1]).all()
        or (
            rows.groupby(["subject", "draw", "view"])[
                ["start0", "start1", "treatment_first", "empty"]
            ].nunique()
            != 1
        )
        .any()
        .any()
    ):
        raise ValueError("Unpaired observations or invalid credit")
    table = actual.credit.unstack("view").groupby(level=["method", "subject"]).mean()
    table["switched"] = (table.FP + table.PF) / 2
    table["matched"] = (table.FF + table.PP) / 2
    table["gap"] = table.matched - table.switched
    tables = {m: table.loc[m] for m in [BASE, *KEYS, *SLOTS]}
    for arm in "AB":
        tables[arm] = sum(tables[m] for m in SLOTS if m.startswith(arm)) / 5
    subjects = pd.concat(tables, names=["method", "subject"])
    subjects["gain"] = subjects.switched - tables[BASE].switched.reindex(
        subjects.index, level="subject"
    )
    summary = subjects.groupby(level="method", sort=False).mean()
    contrasts_to_report = [
        ("B", "A"),
        *[(m, BASE) for m in ("A", "B", *LEADERS, *KEYS, *[s for s in SLOTS if s not in LEADERS])],
        ("cbramod", "spectral"),
        ("labram", "spectral"),
    ]
    differences = pd.DataFrame(
        {f"{a} minus {b}": tables[a].switched - tables[b].switched for a, b in contrasts_to_report}
    )
    omitted = (differences.sum() - differences) / (n_subjects - 1)
    paired = differences.T.add_prefix("subject_")
    paired["mean"] = differences.mean()
    paired["omit_min"] = omitted.min()
    paired["omit_max"] = omitted.max()
    return subjects, summary, paired


def main():
    out = runio.run_dir(RUN)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol, split, folder, codes = preflight()
        fits = {m: fit_fixed(data.discovery_pairs(*data.current_store(), m, split)) for m in KEYS}
        freeze(out, protocol)
        print("Protocol frozen. Extracting and checking reserved nights.", flush=True)
        pairs = reserved_pairs(split, protocol)
        plan = list(schedule(pairs, DRAWS))
        rows = score(pairs, plan, fits, codes, folder, protocol["image"])
        subjects, summary, paired = reports(rows, 6, DRAWS)
        rows.to_parquet(out / "views.parquet", index=False)
        subjects.to_csv(out / "subjects.csv")
        summary.to_csv(out / "summary.csv")
        paired.to_csv(out / "paired.csv")
        runio.write_manifest(
            RUN,
            {
                "protocol": protocol,
                "artifacts": {
                    f: runio.file_sha256(out / f)
                    for f in (
                        "protocol.json",
                        "views.parquet",
                        "subjects.csv",
                        "summary.csv",
                        "paired.csv",
                    )
                },
            },
        )
        print((summary[["switched", "matched", "gain"]] * 100).round(2).to_string())
        print("Results in", out)


if __name__ == "__main__":
    main()
