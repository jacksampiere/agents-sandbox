
import numpy as np

def fit(training_subjects):
    """
    Fit the model using training subjects.
    Returns state dict with fitted parameters.
    """
    # Compute lead-specific score statistics from training data
    lead_offsets = []
    for s in training_subjects:
        for cond in ['control', 'intervention']:
            sf = np.mean(s[cond]['F']['bands'][:, 3]) - np.mean(s[cond]['F']['bands'][:, 1])
            sp = np.mean(s[cond]['P']['bands'][:, 3]) - np.mean(s[cond]['P']['bands'][:, 1])
            lead_offsets.append(sf - sp)
    
    lead_offset_FP = float(np.mean(lead_offsets))
    
    return {
        'lead_offset_FP': lead_offset_FP,
    }

def predict(state, a, b):
    """
    Predict which recording is the intervention night.
    Returns positive if a is intervention, negative if b is intervention.
    
    Uses sigma (12-16 Hz) minus theta (4-8 Hz) band score.
    Takes top 50% sigma epochs within each window (spindle-rich).
    """
    def score_recording(rec):
        bands = rec['bands']  # (n, 5)
        if len(bands) == 0:
            return 0.0
        
        sigma = bands[:, 3]  # 12-16 Hz
        theta = bands[:, 1]  # 4-8 Hz
        
        # Spindle-rich: use epochs with sigma above per-window median
        sigma_thresh = np.median(sigma)
        top_mask = sigma >= sigma_thresh
        
        if top_mask.sum() >= 3:
            return np.mean(sigma[top_mask]) - np.mean(theta[top_mask])
        else:
            return np.mean(sigma) - np.mean(theta)
    
    score_a = score_recording(a)
    score_b = score_recording(b)
    
    return score_a - score_b
