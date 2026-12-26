
import numpy as np

def compute_sigma_theta_score(rec):
    """Compute sigma - theta score from recording (N2 epochs preferred)."""
    mask = rec['stage'] == 'N2'
    if mask.sum() < 10:
        mask = np.ones(len(rec['stage']), dtype=bool)
    # sigma band index 3, theta band index 1 (bands: delta,theta,alpha,sigma,beta)
    return float((rec['bands'][mask, 3] - rec['bands'][mask, 1]).mean())

def fit(training_subjects):
    """
    Learn lead-specific baseline statistics for the sigma-theta score.
    Both conditions are pooled per lead so the calibration is unbiased
    with respect to condition and captures only lead-dependent offsets.
    Returns a state dict with per-lead mean and std.
    """
    train_scores = {'F': [], 'P': []}
    for s in training_subjects:
        for cond in ['control', 'intervention']:
            for lead in ['F', 'P']:
                score = compute_sigma_theta_score(s[cond][lead])
                train_scores[lead].append(score)
    lead_mean = {l: float(np.mean(v)) for l, v in train_scores.items()}
    lead_std = {l: float(np.std(v)) if np.std(v) > 1e-10 else 1.0
                for l, v in train_scores.items()}
    return {'lead_mean': lead_mean, 'lead_std': lead_std}

def predict(state, a, b):
    """
    Identify which of the two recordings comes from the intervention night.
    a and b carry recordings from different leads of the same (unseen) subject.
    Returns a finite signed scalar: positive -> a is intervention,
    negative -> b is intervention, |value| <= 1e-12 is a tie.
    """
    lead_mean = state['lead_mean']
    lead_std = state['lead_std']

    a_score = compute_sigma_theta_score(a)
    b_score = compute_sigma_theta_score(b)

    # Calibrate each score relative to its lead-specific population distribution
    a_norm = (a_score - lead_mean[a['lead']]) / lead_std[a['lead']]
    b_norm = (b_score - lead_mean[b['lead']]) / lead_std[b['lead']]

    return float(a_norm - b_norm)
