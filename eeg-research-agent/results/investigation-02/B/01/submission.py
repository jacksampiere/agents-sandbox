
import numpy as np

def fit(training_subjects):
    """Fit the prediction model from training data."""
    # Compute lead-specific band offsets (F vs P)
    # This calibrates for the systematic difference between Fpz-Cz and Pz-Oz leads
    offsets = []
    for band_idx in range(5):
        F_vals = []
        P_vals = []
        for s in training_subjects:
            for cond in ['control', 'intervention']:
                F_vals.append(np.mean(s[cond]['F']['bands'][:, band_idx]))
                P_vals.append(np.mean(s[cond]['P']['bands'][:, band_idx]))
        offsets.append(np.mean(F_vals) - np.mean(P_vals))
    
    state = {
        'lead_offsets': np.array(offsets),  # shape (5,), F-P offset per band
        'n2_weight': 1.0,  # weight for N2-only score (1.0 = pure N2 when available)
    }
    return state

def predict(state, a, b):
    """
    Predict which recording is the intervention night.
    Returns positive if a is intervention, negative if b is intervention.
    
    Score = calibrated sigma-theta in N2 epochs (or all epochs if N2 unavailable).
    Lead calibration removes the systematic Fpz-Cz vs Pz-Oz band-power offset.
    """
    lead_offsets = state['lead_offsets']
    n2_weight = state['n2_weight']
    
    def compute_score(w):
        is_F = (w['lead'] == 'F')
        # Apply lead offset only for F lead (calibrate to P-lead scale)
        off = lead_offsets if is_F else np.zeros(5)
        
        # All-epoch sigma-theta score with lead calibration
        bands_all = np.mean(w['bands'], axis=0) - off
        score_all = bands_all[3] - bands_all[1]
        
        # N2-only score with lead calibration (spindles are clearest in N2)
        if n2_weight > 0:
            mask_n2 = w['stage'] == 'N2'
            if mask_n2.sum() > 0:
                bands_n2 = np.mean(w['bands'][mask_n2], axis=0) - off
                score_n2 = bands_n2[3] - bands_n2[1]
                return (1 - n2_weight) * score_all + n2_weight * score_n2
        
        return score_all
    
    score_a = compute_score(a)
    score_b = compute_score(b)
    
    return score_a - score_b
