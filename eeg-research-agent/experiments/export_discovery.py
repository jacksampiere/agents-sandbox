"""Create a separate discovery export. Run with the sibling extraction environment."""

import json
import os
import secrets

import numpy as np
from build_features import check_isolation
from scipy.signal import welch

from leadshift import LEADS, PROJECT_ROOT, contrasts, data, extract, features, runio


def main():
    from eeg_explorer import sleep_edf

    split = data.read_split(data.SPLIT_PATH)
    published = json.loads((PROJECT_ROOT / "results/provenance.json").read_text())
    root, key = data.current_store()
    paths = [key, data.SPLIT_PATH, *root.glob("*/*.parquet")]
    hashes = {str(p.relative_to(PROJECT_ROOT)): runio.file_sha256(p) for p in paths}
    if hashes != published["input_sha256"] or split.digest != published["split"]["digest"]:
        raise ValueError("Phase 1 inputs differ from reviewed provenance")
    refs = {r: data.discovery_pairs(root, key, r, split) for r in extract.REPRESENTATIONS}
    records, labels = extract.telemetry_records()
    records = [r for r in records if r.subject_id in split.discovery]
    aliases = {s: secrets.token_hex(6) for s in split.discovery}
    secrets.SystemRandom().shuffle(records)
    adapters = extract.load_adapters()
    rid = runio.new_run_id("discovery")
    out = runio.run_dir(rid)
    print(out, flush=True)
    checks = []
    drops = count = 0
    files = {}
    for rec in records:
        sid = rec.subject_id
        cond = contrasts.CONDITION_INDEX[labels[sid, rec.night]]
        name = ("control", "intervention")[cond]
        x, index, fs = sleep_edf.load_record(rec)
        if fs != 100 or x.shape[1:] != (2, 3000):
            raise ValueError("Unexpected recording dimensions")
        stages = index.sleep_stage.to_numpy(dtype="U4")
        f = {(r, l): extract.lead_features(x, l, r, adapters, fs) for l in LEADS for r in refs}
        mask = features.eligible_mask(stages)
        for l in LEADS:
            mask &= features.finite_mask(f["spectral", l])
        before = mask.sum()
        for a in f.values():
            mask &= features.finite_mask(a)
        drops += int(before - mask.sum())
        count += int(mask.sum())
        night = {k: features.pool_night(v, mask) for k, v in f.items()}
        if not checks:
            checks = check_isolation(x[:8], night, adapters, fs)
            if len(checks) != 9 or not all(c["passed"] for c in checks):
                raise ValueError("Lead isolation failed")
        pos = np.array([int(e.rsplit("-E", 1)[1]) for e in index.epoch_id])[mask]
        if not (np.diff(pos) > 0).all() or not set(stages[mask]) <= set(features.SLEEP_STAGES):
            raise ValueError("Invalid alignment")
        for i, l in enumerate(LEADS):
            signal = x[mask, i]
            n = round(fs * features.WELCH_WINDOW_S)
            hz, psd = welch(
                signal.astype(float),
                fs=fs,
                window="hann",
                nperseg=n,
                noverlap=round(n * features.WELCH_OVERLAP),
                detrend="constant",
            )
            common = {
                "eeg": signal,
                "stage": stages[mask],
                "epoch": pos - pos[0],
                "hz": hz,
                "psd": psd,
                "bands": f["spectral", l][mask],
            }
            extra = {f"z{j}": f[r, l][mask] for j, r in enumerate(extract.ENCODERS, 1)}
            for group, values in [("common", common), ("extra", extra)]:
                p = out / group / aliases[sid] / f"{name}_{l}.npz"
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open("xb") as stream:
                    np.savez(stream, **values)
                os.utime(p, (0, 0))
                files[str(p.relative_to(out))] = runio.file_sha256(p)
                with np.load(p, allow_pickle=False) as saved:
                    for k, a in values.items():
                        np.testing.assert_array_equal(saved[k], a)
                        if a.dtype.kind != "U" and not np.isfinite(a).all():
                            raise ValueError("Nonfinite array")
            for r, ref in refs.items():
                np.testing.assert_allclose(
                    night[r, l], ref.subject(sid)[cond, i], rtol=1e-5, atol=1e-6
                )
    if len(files) != 16 * 8:
        raise ValueError("Incomplete discovery export")
    runio.write_manifest(
        rid,
        {
            "split": split.digest,
            "subjects": aliases,
            "files": files,
            "inputs": hashes,
            "epochs": count,
            "encoder_drops": drops,
            "isolation": checks,
            "weights": extract.encoder_weight_hashes(adapters),
            "preprocessing": extract.preprocessing_facts(),
            "sibling": runio.sibling_commit(extract.SIBLING_ROOT),
        },
    )
    print(count, drops, flush=True)


if __name__ == "__main__":
    main()
