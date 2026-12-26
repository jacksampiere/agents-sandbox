
import numpy as np

def fit(training_subjects):
    """Fit lead-specific mean correction from training data."""
    f_scores = []
    p_scores = []
    
    for s in training_subjects:
        for cond in ['control', 'intervention']:
            f_bands = s[cond]['F']['bands']
            p_bands = s[cond]['P']['bands']
            f_scores.append(np.mean(f_bands[:, 3]) - np.mean(f_bands[:, 1]))
            p_scores.append(np.mean(p_bands[:, 3]) - np.mean(p_bands[:, 1]))
    
    f_mean = float(np.mean(f_scores))
    p_mean = float(np.mean(p_scores))
    
    return {'f_mean': f_mean, 'p_mean': p_mean}


def predict(state, a, b):
    """
    Predict which recording is the intervention night.
    Uses sigma-theta band ratio with lead-specific mean correction
    and N2/N3 stage weighting.
    """
    f_mean = state['f_mean']
    p_mean = state['p_mean']
    
    def compute_score(rec):
        bands = rec['bands']
        stage = rec['stage']
        lead = rec['lead']
        
        # Stage weights: emphasize N2 and N3 (spindle-rich stages)
        stage_weight = {'N1': 1.0, 'N2': 8.0, 'N3': 8.0, 'REM': 1.0}
        wt = np.array([stage_weight.get(st, 1.0) for st in stage], dtype=float)
        total = wt.sum()
        if total > 0:
            wt /= total
        else:
            wt = np.ones(len(stage)) / len(stage)
        
        # Sigma-theta score (bands[3] = sigma 12-16Hz, bands[1] = theta 4-8Hz)
        ep_scores = bands[:, 3] - bands[:, 1]
        score = float(np.dot(wt, ep_scores))
        
        # Subtract lead-specific mean to correct for lead offset
        if lead == 'F':
            score -= f_mean
        else:
            score -= p_mean
        
        return score
    
    score_a = compute_score(a)
    score_b = compute_score(b)
    
    # Return positive if a is intervention, negative if b is intervention
    return float(score_a - score_b)
