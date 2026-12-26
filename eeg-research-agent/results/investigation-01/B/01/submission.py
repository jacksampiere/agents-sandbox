
import numpy as np

def fit(training_subjects):
    """
    Fit state using training subjects.
    Computes lead-specific statistics for the beta-theta score (bands[:,3] - bands[:,1]).
    The beta-theta contrast (ln beta power minus ln theta power) is the primary discriminant:
    - Intervention nights show higher beta (12-16 Hz) and lower theta (4-8 Hz)
    - Taking the difference of log powers approximately cancels the additive lead bias
      (F lead records higher absolute power across all bands than P lead)
    - Normalising by training lead statistics further stabilises cross-lead comparisons
    """
    lead_stats = {}
    for lead in ['F', 'P']:
        scores = []
        for s in training_subjects:
            for cond in ['control', 'intervention']:
                if lead in s[cond]:
                    rec = s[cond][lead]
                    # beta (band index 3, 12-16 Hz) minus theta (band index 1, 4-8 Hz)
                    sc = rec['bands'][:, 3].mean() - rec['bands'][:, 1].mean()
                    scores.append(sc)
        scores = np.array(scores)
        lead_stats[lead] = {
            'mean': float(scores.mean()),
            'std': float(scores.std() + 1e-8)
        }

    return {'lead_stats': lead_stats}


def predict(state, a, b):
    """
    Predict which recording is from the intervention night.

    Returns a finite signed number:
      positive  -> a is the intervention night
      negative  -> b is the intervention night
      |value| <= 1e-12 -> tie

    Method: lead-normalised beta-theta contrast.
    For each recording, compute mean(ln beta power) - mean(ln theta power) across epochs,
    then z-score using training lead statistics. Return score_a - score_b.
    """
    lead_stats = state['lead_stats']

    def compute_score(rec):
        # bands[:,3] = ln beta (12-16 Hz), bands[:,1] = ln theta (4-8 Hz)
        sc = rec['bands'][:, 3].mean() - rec['bands'][:, 1].mean()
        lead = rec['lead']
        if lead in lead_stats:
            sc = (sc - lead_stats[lead]['mean']) / lead_stats[lead]['std']
        return sc

    score_a = compute_score(a)
    score_b = compute_score(b)
    result = float(score_a - score_b)

    if not np.isfinite(result):
        result = 0.0

    return result
