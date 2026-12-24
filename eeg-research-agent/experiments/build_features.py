"""Build versioned single-lead night vectors in the sibling extraction environment."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leadshift import LEADS, PROJECT_ROOT, data, extract, features, isolation, runio

# --- config (edit here) ---
COHORT = "telemetry"


def check_isolation(probe, night, adapters, sfreq):
    """Probe the same extraction path used to create every vector."""
    rows = []
    for i, lead in enumerate(LEADS):
        _, channels = extract.lead_epochs(probe, lead)
        for rep in extract.REPRESENTATIONS:

            def embed(epochs, channels, sfreq, lead=lead, rep=rep):
                return extract.lead_features(epochs, lead, rep, adapters, sfreq)

            result = isolation.check_lead_isolation(embed, probe, lead, i, channels, sfreq, rep)
            if not np.array_equal(embed(probe, channels, sfreq), embed(probe, channels, sfreq)):
                raise ValueError(f"{rep}/{lead} is not deterministic")
            rows.append(result.as_row())
    for rep in extract.REPRESENTATIONS:
        rows.append(isolation.check_leads_differ(night[rep, "F"], night[rep, "P"], rep).as_row())
    return rows


def main():
    records, conditions = extract.telemetry_records()
    subjects = sorted({r.subject_id for r in records})
    split = data.freeze_split(subjects)
    run_id = runio.new_run_id("build")
    out = runio.run_dir(run_id)
    feature_root = PROJECT_ROOT / "features" / run_id
    condition_path = out / "conditions.parquet"
    print(f"Building {len(records)} nights in {feature_root}")
    pd.DataFrame(
        [
            {
                "subject_id": r.subject_id,
                "night": r.night,
                "condition": conditions[r.subject_id, r.night],
            }
            for r in records
        ]
    ).to_parquet(condition_path, index=False)
    labels = features.read_condition_key(condition_path)
    if len(labels) != 2 * len(subjects):
        raise ValueError("Expected two labelled nights per subject")

    adapters = extract.load_adapters()
    weight_hashes = extract.encoder_weight_hashes(adapters)
    print(f"\n[encoders] {', '.join(adapters)} + {extract.SPECTRAL} comparator")

    rows: list[dict] = []
    vectors: dict[tuple[str, str], list[np.ndarray]] = {
        (rep, lead): [] for rep in extract.REPRESENTATIONS for lead in LEADS
    }
    coverage: list[dict] = []
    isolation_rows: list[dict] = []
    sfreqs: set[float] = set()

    from eeg_explorer import sleep_edf

    with runio.Timer() as total_timer:
        for i, rec in enumerate(records, 1):
            with runio.Timer() as load_timer:
                epochs, index, sfreq = sleep_edf.load_record(rec)
            sfreqs.add(sfreq)

            with runio.Timer() as embed_timer:
                night, diag = extract.night_vectors(epochs, index["sleep_stage"], sfreq, adapters)

            for key, vec in night.items():
                vectors[key].append(vec)
            rows.append(
                {
                    "cohort": COHORT,
                    "subject_id": rec.subject_id,
                    "night": rec.night,
                    "record_id": rec.record_id,
                }
            )

            stages = index["sleep_stage"].value_counts().to_dict()
            coverage.append(
                {
                    "subject_id": rec.subject_id,
                    "night": rec.night,
                    "set": "reserved" if rec.subject_id in split.reserved else "discovery",
                    **diag,
                    **{f"n_{s}": int(stages.get(s, 0)) for s in ("W", *features.SLEEP_STAGES)},
                    "load_s": round(load_timer.seconds, 2),
                    "embed_s": round(embed_timer.seconds, 2),
                }
            )

            if not isolation_rows and rec.subject_id in split.discovery:
                isolation_rows = check_isolation(epochs[:8], night, adapters, sfreq)

            print(
                f"  [{i}/{len(records)}] {rec.record_id} {rec.subject_id} n{rec.night}: "
                f"{diag['n_epochs_pooled']}/{diag['n_epochs_total']} pooled "
                f"({load_timer.seconds:.1f}s load, {embed_timer.seconds:.1f}s embed)",
                flush=True,
            )

    for rep in extract.REPRESENTATIONS:
        for lead in LEADS:
            store_rows = [{**r, "lead": lead, "representation": rep} for r in rows]
            features.write_night_features(
                feature_root / rep, lead, store_rows, np.stack(vectors[(rep, lead)])
            )

    coverage_frame = pd.DataFrame(coverage)
    coverage_frame.to_parquet(out / "coverage.parquet", index=False)
    isolation_frame = pd.DataFrame(isolation_rows)
    isolation_frame.to_parquet(out / "isolation.parquet", index=False)

    print("\n[isolation] perturb the other lead, require identical output")
    for _, r in isolation_frame.iterrows():
        flag = "PASS" if r["passed"] else "FAIL"
        print(f"  {flag}  {r['representation']:9s} lead {r['lead']}: {r['detail']}")

    print("\n[coverage] eligible epochs per night")
    for grp, sub in coverage_frame.groupby("set"):
        print(
            f"  {grp:9s} n_nights={len(sub)} subjects={sub.subject_id.nunique()} "
            f"pooled: min={sub.n_epochs_pooled.min()} "
            f"median={int(sub.n_epochs_pooled.median())} max={sub.n_epochs_pooled.max()}"
        )

    all_passed = len(isolation_frame) == 3 * len(extract.REPRESENTATIONS) and bool(
        isolation_frame["passed"].all()
    )
    runio.write_manifest(
        run_id,
        {
            "phase": "build",
            "cohort": COHORT,
            "split": {
                "digest": split.digest,
                "version": split.version,
                "n_reserved": len(split.reserved),
                "n_discovery": len(split.discovery),
            },
            "sibling": {
                "root": str(extract.SIBLING_ROOT),
                "commit": runio.sibling_commit(extract.SIBLING_ROOT),
            },
            "inputs": {
                "data_root": str(extract.DATA_ROOT),
                "n_records": len(records),
                "n_subjects": len(subjects),
                "source_sfreq_hz": sorted(sfreqs),
                # EDF integrity is established upstream, against PhysioNet's own SHA256SUMS at
                # download time, which is stronger provenance than a hash computed here.
                "edf_integrity": "verify against PhysioNet SHA256SUMS before building",
                "split_file_sha256": runio.file_sha256(data.SPLIT_PATH),
            },
            "representations": list(extract.REPRESENTATIONS),
            "encoder_weight_sha256": weight_hashes,
            "encoder_facts": {
                name: {
                    "embedding_dim": a.facts.embedding_dim,
                    "sampling_rate_hz": a.facts.sampling_rate_hz,
                    "epoch_input_s": a.facts.epoch_input_s,
                    "patch_s": a.facts.patch_s,
                    "expected_montage": a.facts.expected_montage,
                }
                for name, a in adapters.items()
            },
            "preprocessing": {
                **extract.preprocessing_facts(),
                "excluded_stages": list(features.EXCLUDED_STAGES),
                "pooling": "equal-weight mean over the shared eligible-epoch mask",
                "bands_hz": [list(b) for b in features.BANDS_HZ],
                "welch_window_s": features.WELCH_WINDOW_S,
                "welch_overlap": features.WELCH_OVERLAP,
                "power_floor": features.POWER_FLOOR,
            },
            "seeds": {"isolation": 41},
            "timing_s": {"total": round(total_timer.seconds, 1)},
            "tests": {"lead_isolation_all_passed": all_passed},
            "artifacts": {
                "conditions": "conditions.parquet",
                "coverage": "coverage.parquet",
                "isolation": "isolation.parquet",
                "feature_store": str(feature_root.relative_to(PROJECT_ROOT)),
            },
        },
    )
    print(f"\n[done] {total_timer.seconds:.0f}s total; manifest in {out}")
    if not all_passed:
        raise SystemExit("lead isolation FAILED — the lead comparison is blocked")
    data.publish(run_id)


if __name__ == "__main__":
    main()
