# Final evaluation · 15 minutes per night

[Findings](../../docs/FINDINGS.md#final-evaluation) · [Frozen protocol](protocol.json) · [Investigation 02 submissions](../investigation-02/README.md)

We fit the ten submitted procedures on 16 discovery subjects and evaluated them alongside four baselines on six new subjects. Every method saw the same 100 window pairs per subject. All scores are proportions.

- [Summary](summary.csv) gives each subject equal weight. A and B average five submissions each. Only B had access to pretrained embeddings. The first letter in each view identifies the placebo lead and the second the medication lead. The gap is matched minus switched accuracy. Gain is switched accuracy minus the sigma-minus-theta baseline.
- [Paired differences](paired.csv) compares switched accuracy within subjects. The primary comparison, B minus A, averaged −0.38 percentage points. The last two columns give the lowest and highest means after omitting one subject at a time. These are sensitivity checks, not confidence limits.

The [archive command](../../docs/REPRODUCIBILITY.md#archive-the-aggregate-results) verifies the three source files against the completed run manifest. The summary and protocol are byte-for-byte copies. The paired table retains the original aggregate values and omits the six individual columns. The private run remains in `runs/heldout/`.
