
import numpy as np

def fit(training_subjects):
    """
    Fit lead-specific calibration statistics from training data.
    
    For each lead (F=Fpz-Cz, P=Pz-Oz), compute the grand mean and standard
    deviation of the sigma-theta score (ln power 12-16Hz minus ln power 4-8Hz)
    pooled across both conditions and all subjects. These parameters are used
    at prediction time to z-score each recording's raw score onto a common scale,
    removing systematic lead-specific bias.
    """
    stats = {}
    for lead in ['F', 'P']:
        all_scores = []
        for s in training_subjects:
            for cond in ['control', 'intervention']:
                b = s[cond][lead]['bands']
                # sigma (band index 3: 12-16 Hz) minus theta (band index 1: 4-8 Hz)
                score = float(np.mean(b[:, 3]) - np.mean(b[:, 1]))
                all_scores.append(score)
        stats[lead] = {
            'mu': float(np.mean(all_scores)),
            'sigma': float(np.std(all_scores))
        }
    return {'stats': stats}


def predict(state, a, b):
    """
    Predict which recording is from the intervention night.

    Returns a positive value if recording a is the intervention night,
    negative if recording b is the intervention night.

    Method: compute the sigma-theta log-power ratio for each recording,
    then z-score using lead-specific training statistics, and return the
    difference. This calibration corrects for the systematic ~0.14 neper
    offset between the Fpz-Cz (F) and Pz-Oz (P) leads.
    """
    stats = state['stats']

    def score(rec):
        bands = rec['bands']   # shape (n_epochs, 5)
        lead = rec['lead']     # 'F' or 'P'
        # Sigma-theta ratio: mean ln-power 12-16 Hz minus mean ln-power 4-8 Hz
        raw = float(np.mean(bands[:, 3]) - np.mean(bands[:, 1]))
        # Standardise using lead-specific training moments
        mu = stats[lead]['mu']
        sigma = stats[lead]['sigma']
        return (raw - mu) / sigma

    sa = score(a)
    sb = score(b)
    return float(sa - sb)
