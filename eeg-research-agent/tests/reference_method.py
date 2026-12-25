"""Private reference fixture. Run as source inside isolated replay only."""

import numpy as np


def vector(record):
    return record["bands"].mean(axis=0, dtype=float)


def fit(training_subjects):
    x = np.array(
        [
            [[vector(s[c][l]) for l in "FP"] for c in ("control", "intervention")]
            for s in training_subjects
        ]
    )
    obs = x.reshape(-1, 5)
    scale = obs.std(axis=0)
    scale[scale == 0] = 1
    center = obs.mean(axis=0)
    z = (x - center) / scale
    return center, scale, (z[:, 1] - z[:, 0]).mean(axis=(0, 1))


def predict(state, a, b):
    center, scale, direction = state
    return direction @ (((vector(a) - center) / scale) - ((vector(b) - center) / scale))
