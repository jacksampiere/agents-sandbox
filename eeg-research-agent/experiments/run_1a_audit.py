"""1A | Audit the inputs, freeze the split, build per-lead features, prove lead isolation.

Run from the project root, in the sibling's environment (it holds torch, mne and braindecode):

    PYTHONPATH=src:../eeg-embedding-explorer/src \
      uv --project ../eeg-embedding-explorer run python experiments/run_1a_audit.py

Order is deliberate. The split is frozen from roster identifiers before any feature is computed, so
no outcome can influence it. Reserved subjects are embedded too — structural completeness across the
roster is checked — but only their counts are reported, and the geometry and 1C steps read the
discovery roster alone.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leadshift import LEADS, PROJECT_ROOT, extract, features, isolation, roster, runio

# --- config (edit here) ---
COHORT = "telemetry"
FEATURE_ROOT = PROJECT_ROOT / "features" / COHORT
SPLIT_PATH = PROJECT_ROOT / "splits" / f"{COHORT}.json"
CONDITION_PATH = PROJECT_ROOT / "splits" / f"{COHORT}_conditions.parquet"
ISOLATION_EPOCHS = 8  # epochs used for the perturbation test, per representation and lead
RECORD_LIMIT: int | None = None  # e.g. 2 for a quick end-to-end check


def main() -> None:
    limited = RECORD_LIMIT is not None
    run_id = runio.new_run_id("1a-smoke" if limited else "1a-audit")
    out = runio.run_dir(run_id)

    # A truncated run must never be mistakable for the real thing. Its stores go to a scratch
    # path, so a quick check cannot overwrite the artifacts a later analysis will read.
    feature_root = (PROJECT_ROOT / "features" / f"{COHORT}-smoke") if limited else FEATURE_ROOT
    condition_path = out / f"{COHORT}_conditions.parquet" if limited else CONDITION_PATH
    print(f"run {run_id}\n  results -> {out}\n  features -> {feature_root}")
    if limited:
        print(f"  SMOKE RUN: {RECORD_LIMIT} records only; real stores untouched")

    # --- 1. roster and pairing -------------------------------------------------
    records, conditions = extract.telemetry_records()
    if limited:
        records = records[:RECORD_LIMIT]
    subjects = sorted({r.subject_id for r in records})
    print(f"\n[roster] {len(records)} nights, {len(subjects)} subjects")

    nights_per_subject = pd.Series([r.subject_id for r in records]).value_counts()
    bad_pairing = nights_per_subject[nights_per_subject != 2].to_dict()
    missing_condition = [
        (r.subject_id, r.night) for r in records if (r.subject_id, r.night) not in conditions
    ]
    if not limited and (bad_pairing or missing_condition):
        raise SystemExit(
            f"pairing or label problem blocks treatment analysis: "
            f"bad_pairing={bad_pairing} missing_condition={missing_condition}"
        )

    # --- 2. freeze the split, from roster ids alone ----------------------------
    if SPLIT_PATH.exists():
        split = roster.read_split(SPLIT_PATH)
        print(f"[split] reusing frozen split, digest {split.digest[:12]}")
    else:
        split = roster.make_split(subjects, COHORT)
        roster.write_split(split, SPLIT_PATH)
        print(f"[split] FROZEN, digest {split.digest[:12]} -> {SPLIT_PATH}")
    print(f"  reserved  ({len(split.reserved)}): {', '.join(split.reserved)}")
    print(f"  discovery ({len(split.discovery)}): {', '.join(split.discovery)}")

    # The condition key is held apart from the feature store.
    pd.DataFrame(
        [
            {
                "subject_id": r.subject_id,
                "night": r.night,
                "condition": conditions[(r.subject_id, r.night)],
            }
            for r in records
        ]
    ).to_parquet(condition_path, index=False)

    # --- 3. per-lead features --------------------------------------------------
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

            # Isolation is checked on the first discovery record only: it is a property of the
            # computation path, not of the data, so one record settles it per representation.
            if not isolation_rows and rec.subject_id in split.discovery:
                probe = epochs[:ISOLATION_EPOCHS]
                for lead in LEADS:
                    _, channels = extract.lead_epochs(probe, lead)
                    lead_i = LEADS.index(lead)
                    for rep in extract.REPRESENTATIONS:
                        isolation_rows.append(
                            isolation.check_lead_isolation(
                                # The production path itself, not a copy of it: a slicing bug in
                                # extract.lead_features cannot pass this check.
                                lambda e, c, s, r=rep, ln=lead: extract.lead_features(
                                    e, ln, r, adapters, s
                                ),
                                probe,
                                lead,
                                lead_i,
                                channels,
                                sfreq,
                                rep,
                            ).as_row()
                        )
                # Determinism is a precondition for the bitwise isolation test above to mean
                # anything: an encoder with dropout left active would fail isolation spuriously,
                # or mask a real leak behind run-to-run noise.
                for rep in extract.REPRESENTATIONS:
                    for lead in LEADS:
                        if not np.array_equal(
                            extract.lead_features(probe, lead, rep, adapters, sfreq),
                            extract.lead_features(probe, lead, rep, adapters, sfreq),
                        ):
                            raise SystemExit(
                                f"{rep}/{lead} is not deterministic across calls; bitwise "
                                "isolation results cannot be trusted"
                            )
                # Complement: the two derivations must actually differ.
                for rep in extract.REPRESENTATIONS:
                    isolation_rows.append(
                        isolation.check_leads_differ(
                            night[(rep, "F")], night[(rep, "P")], rep
                        ).as_row()
                    )

            print(
                f"  [{i}/{len(records)}] {rec.record_id} {rec.subject_id} n{rec.night}: "
                f"{diag['n_epochs_pooled']}/{diag['n_epochs_total']} pooled "
                f"({load_timer.seconds:.1f}s load, {embed_timer.seconds:.1f}s embed)",
                flush=True,
            )

    # --- 4. write stores and artifacts -----------------------------------------
    for rep in extract.REPRESENTATIONS:
        for lead in LEADS:
            store_rows = [{**r, "lead": lead, "representation": rep} for r in rows]
            features.write_night_features(
                feature_root / rep, lead, store_rows, np.stack(vectors[(rep, lead)])
            )

    if not isolation_rows:
        raise SystemExit(
            "no isolation checks ran: they require a discovery subject, and none was reached. "
            "Raise RECORD_LIMIT or clear it."
        )

    coverage_frame = pd.DataFrame(coverage)
    coverage_frame.to_parquet(out / "coverage.parquet", index=False)
    isolation_frame = pd.DataFrame(isolation_rows)
    isolation_frame.to_parquet(out / "isolation.parquet", index=False)

    # --- 5. report --------------------------------------------------------------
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

    all_passed = bool(isolation_frame["passed"].all())
    runio.write_manifest(
        run_id,
        {
            "phase": "1A",
            "cohort": COHORT,
            "split": {
                "digest": split.digest,
                "version": split.version,
                "n_reserved": len(split.reserved),
                "n_discovery": len(split.discovery),
            },
            "record_limit": RECORD_LIMIT,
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
                "edf_integrity": "verified against PhysioNet SHA256SUMS at download",
                "split_file_sha256": runio.file_sha256(SPLIT_PATH),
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
                "coverage": "coverage.parquet",
                "isolation": "isolation.parquet",
                "feature_store": str(feature_root.relative_to(PROJECT_ROOT)),
            },
        },
    )
    print(f"\n[done] {total_timer.seconds:.0f}s total; manifest in {out}")
    if not all_passed:
        raise SystemExit("lead isolation FAILED — the lead comparison is blocked")


if __name__ == "__main__":
    main()
