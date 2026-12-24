# Findings

Results in plain terms, one section per decision point. The numbers, methods and caveats behind
each are in [RESEARCH_LOG.md](RESEARCH_LOG.md); the design is in
[01_DATA_AND_FEASIBILITY.md](01_DATA_AND_FEASIBILITY.md).

---

## Geometry gate — can a medication difference survive an electrode change?

Run `20261224T203511Z-geometry-gate`, 16 discovery subjects. No accuracy has been computed and the
6 reserved subjects remain sealed.

### The question

Every night in this cohort records two electrode derivations at once, Fpz-Cz (F) and Pz-Oz (P). If
a method learns what temazepam does using one derivation, does it still work when the derivation
changes? Before building the apparatus to answer that, we measured whether the answer could be
anything but "no".

Two quantities decide it, for each of the three representations (two frozen EEG encoders and a
fixed spectral comparator):

- **Is there a drug effect at all?** The average difference between a subject's drug and placebo
  nights has to be larger than what pure noise would produce.
- **Does the electrode difference drown it?** Switching electrode changes a recording too. We
  subtract the cohort's average electrode gap to cancel it, but each subject's gap differs a little
  from that average, and the leftover competes with the drug effect.

### What we found

| | LaBraM | CBraMod | Spectral |
|---|---|---|---|
| Drug effect real, not noise? | yes | yes | yes |
| Leftover electrode error vs drug signal | **1.52** | **0.51** | 0.71 |
| Subjects agree on what the drug does | 0.52 | 0.63 | **0.81** |

The middle row is the one that matters. **Below 1 means the drug signal is bigger than the leftover
interference, so a comparison across electrodes should work. Above 1 means it cannot.**

Three things follow.

1. **A drug effect exists in all three representations.** At 16 subjects this was not guaranteed.
   It is the precondition for everything else.
2. **The electrode gap is far larger than the drug effect — and that mostly does not matter.** The
   raw size ratio is 3.6 to 16, which looks fatal. But the scoring rule compares nights along a
   single direction, and most of the leftover electrode error points in directions it never looks
   at. Two of the three representations come out usable.
3. **The electrode-aware encoder is the worst one.** LaBraM carries trained position information
   for both electrodes; it is the only representation where the leftover error exceeds the drug
   signal, and its subjects agree least about what the drug does. CBraMod cannot represent which
   electrode it saw at all, and carries the most drug signal.

### What it means

The study is viable, but the question has changed shape. "Does a medication difference survive an
electrode change?" has no single answer here: it survives in some representations and not others.
**Which representation you choose matters more than whether you correct for the electrode.** That is
a more useful finding than the one originally sought, and it makes representation choice an object
of study rather than a setup detail.

### Next steps

Build the blinded evaluation (1C) in reduced form, and **write down the prediction before computing
any accuracy**:

> LaBraM near chance when electrodes differ; CBraMod and the spectral comparator above chance;
> all three well above chance when electrodes match.

Pre-registering that is what lets the evaluation come out wrong. Without it, any result can be
narrated as a success after the fact.

### What could reverse this

- **The usable numbers are optimistic.** The leftover-versus-signal ratios were computed using all
  16 subjects at once. Done properly — holding each subject out — they will be worse, possibly
  enough to move the spectral comparator into LaBraM's unusable regime.
- **A single fixed correction may be the wrong tool.** The electrode gap appears to shift depending
  on the drug condition, by roughly as much as it varies between subjects. The measurement cannot
  separate that from ordinary night-to-night noise, so it is an upper bound — but if even half of it
  is real, 1C's results are a floor rather than an estimate, and a condition-aware correction would
  do better.
