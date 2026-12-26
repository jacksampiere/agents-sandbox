
import numpy as np

def fit(training_subjects):
    """
    Learn per-lead distribution of sigma-delta ratio (log sigma / log delta)
    from N2 and N3 sleep epochs across training subjects.
    Both control and intervention recordings contribute to the distribution.
    """
    lead_vals = {'F': [], 'P': []}
    
    for s in training_subjects:
        for cond in ['control', 'intervention']:
            for lead in ['F', 'P']:
                rec = s[cond][lead]
                mask = np.isin(rec['stage'], ['N2', 'N3'])
                if mask.sum() < 5:
                    mask = np.ones(len(rec['stage']), dtype=bool)
                sigma_delta = rec['bands'][mask, 3].mean() - rec['bands'][mask, 0].mean()
                lead_vals[lead].append(sigma_delta)
    
    state = {
        'lead_mean': {l: np.mean(v) for l, v in lead_vals.items()},
        'lead_std': {l: np.std(v) + 1e-9 for l, v in lead_vals.items()},
    }
    return state

def predict(state, a, b):
    """
    Given two recording dicts (possibly different leads), return a positive
    number if a is the intervention night, negative if b is.
    
    Method: compute the sigma-delta log-power ratio (band 3 minus band 0)
    restricted to N2/N3 epochs, then z-score each recording relative to
    its own lead's training distribution. The recording with the higher
    z-score is predicted as intervention (spindle-band enhancement).
    """
    lead_mean = state['lead_mean']
    lead_std = state['lead_std']
    
    def get_score(rec):
        lead = rec['lead']
        mask = np.isin(rec['stage'], ['N2', 'N3'])
        if mask.sum() < 5:
            mask = np.ones(len(rec['stage']), dtype=bool)
        sigma_delta = rec['bands'][mask, 3].mean() - rec['bands'][mask, 0].mean()
        z = (sigma_delta - lead_mean[lead]) / lead_std[lead]
        return z
    
    score_a = get_score(a)
    score_b = get_score(b)
    
    return float(score_a - score_b)
