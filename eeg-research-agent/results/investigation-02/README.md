# Investigation 02 · Identifying the intervention from 15 minutes per night

[Findings](../../docs/FINDINGS.md#investigation-02) · [Arm summary](summary.csv) · [Individual scores](investigations.csv) · [Prompts and settings](config.json)

Each of the five runs in [A](A/) used conventional inputs. The five in [B](B/) also had access to frozen EEG representations. Compare the two strongest discovery submissions, [A/04](A/04/submission.py) and [B/04](B/04/submission.py).

Each folder includes the agent’s tool history (`trace.jsonl`), interpretation (`report.md`), submitted procedure (`submission.py`) and run metadata (`manifest.json`). The evaluator recorded 20 validation draws per subject in `30-validate.jsonl` and 100 separate scoring draws in `predictions.jsonl`. Use the latter for performance claims.

For switched accuracy, average credit for FP and PF across draws within each subject, then average the 16 subjects equally. Compare with `baseline_credit` on the same rows. Empty pairs receive half credit. The subject IDs in these files are public discovery dataset IDs.

The 63 original files are byte-for-byte copies from `runs/investigation-02/`. From the project directory, refresh them after reviewing the source files with the following command.

```bash
rsync -rc runs/investigation-02/{A,B,config.json,investigations.csv,summary.csv} results/investigation-02/
```
