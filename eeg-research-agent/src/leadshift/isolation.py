"""Lead isolation: proof that a per-lead feature vector saw only its own derivation.

Both derivations come from one EDF and are cut with one hypnogram-aligned index, so they cover the
same physical windows by construction and need no alignment audit. The risk that remains is
*contamination*: an encoder handed one lead may still let the other influence its output through
normalization, a scale channel, or a joint forward pass.

Two checks, proving different things.

:func:`check_lead_isolation` runs the **whole production path** — slice one derivation out, then
embed — over an array whose *other* derivation has been violently corrupted, and requires bitwise
identical output. Because the slice physically removes the other lead, this is a test of the
pipeline *wiring* rather than of the encoder's internals: it fires if the slice ever takes the wrong
axis or index, returns both channels, or an adapter is handed the full array. That is precisely the
plausible mistake, and it is silent without this guard.

:func:`check_leads_differ` is its complement, and catches the opposite failure: a wiring bug that
isolates correctly but reads the *same* derivation twice would pass the test above while quietly
making the whole study vacuous. It requires that F and P give materially different vectors.

Neither check could rescue BENDR, which fails earlier and for a different reason: FPZ is not among
the 19 channels its checkpoint accepts, so Fpz-Cz alone raises, and supplying both leads leaves its
output unchanged from Pz-Oz alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class IsolationResult:
    representation: str
    lead: str
    passed: bool
    max_abs_diff: float
    bitwise_identical: bool
    detail: str

    def as_row(self) -> dict:
        return {
            "representation": self.representation,
            "lead": self.lead,
            "passed": self.passed,
            "max_abs_diff": self.max_abs_diff,
            "bitwise_identical": self.bitwise_identical,
            "detail": self.detail,
        }


def check_lead_isolation(
    embed,
    epochs: np.ndarray,
    lead: str,
    lead_index: int,
    channels: list[str],
    sfreq: float,
    representation: str,
    seed: int = 41,
) -> IsolationResult:
    """Embed ``lead`` twice, corrupting the other lead in between. Identical output means isolated.

    ``embed(epochs, channels, sfreq) -> (N, D)`` must be the *full production path* for this lead:
    it receives the complete ``(N, C, T)`` array and is responsible for its own slicing, so a wiring
    error in that slicing is what this check detects.

    The perturbation is deliberately violent — sign flip, 50x gain, plus noise — so that any
    dependence on the other lead shows up far above floating-point reordering noise.
    """
    x = np.asarray(epochs, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"expected (N, C, T) epochs, got shape {x.shape}")
    other = [i for i in range(x.shape[1]) if i != lead_index]
    if not other:
        raise ValueError("isolation check needs at least two leads present to perturb one")

    baseline = np.asarray(embed(x, channels, sfreq))

    rng = np.random.default_rng(seed)
    perturbed = x.copy()
    for i in other:
        noise = rng.standard_normal(perturbed[:, i, :].shape).astype(np.float32) * 100.0
        perturbed[:, i, :] = -50.0 * perturbed[:, i, :] + noise

    after = np.asarray(embed(perturbed, channels, sfreq))

    if baseline.shape != after.shape:
        return IsolationResult(
            representation,
            lead,
            False,
            float("nan"),
            False,
            f"shape changed under perturbation: {baseline.shape} -> {after.shape}",
        )

    bitwise = bool(np.array_equal(baseline, after))
    max_diff = float(np.max(np.abs(baseline.astype(np.float64) - after.astype(np.float64))))
    detail = (
        "output unchanged when the other lead is corrupted — wiring isolates this lead"
        if bitwise
        else f"output changed when the other lead is corrupted (max |diff| = {max_diff:.3e}) — "
        "the other derivation is reaching this representation and the lead comparison is blocked"
    )
    return IsolationResult(representation, lead, bitwise, max_diff, bitwise, detail)


def check_leads_differ(
    vector_f: np.ndarray,
    vector_p: np.ndarray,
    representation: str,
    rel_tol: float = 1e-6,
) -> IsolationResult:
    """Require that the two derivations give materially different vectors.

    Guards the failure mode :func:`check_lead_isolation` cannot see — reading the same derivation
    twice under two lead names. Such a bug isolates perfectly and makes every lead-switch result
    meaningless, so it is checked explicitly rather than assumed.
    """
    f = np.asarray(vector_f, dtype=np.float64)
    p = np.asarray(vector_p, dtype=np.float64)
    diff = float(np.max(np.abs(f - p)))
    scale = float(max(np.max(np.abs(f)), np.max(np.abs(p)), 1e-30))
    distinct = bool(diff / scale > rel_tol)
    detail = (
        f"F and P differ (max |diff| = {diff:.3e}, relative {diff / scale:.3e})"
        if distinct
        else "F and P vectors are effectively identical — the pipeline is probably reading one "
        "derivation twice, which would make every lead-switch result vacuous"
    )
    return IsolationResult(representation, "F-vs-P", distinct, diff, False, detail)
