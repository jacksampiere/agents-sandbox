
import numpy as np

def fit(training_subjects):
    """
    Fit lead offset for the sigma-theta-alpha score.
    
    Feature: w = [0.2, -1, -1, 1, 0.2] applied to 5-band log powers
    Score = 0.2*delta - theta - alpha + sigma + 0.2*beta
    
    where bands are ln-integrated powers in [0.5-4, 4-8, 8-12, 12-16, 16-25] Hz.
    
    The intervention (sleep-modifying drug) enhances sigma (spindle, 12-16 Hz) power,
    reduces theta (4-8 Hz) and alpha (8-12 Hz) power. The linear combination amplifies
    all three effects simultaneously.
    
    A lead-specific offset is fitted from training data to correct for systematic
    differences between the Fpz-Cz (F) and Pz-Oz (P) leads in this metric.
    """
    w = np.array([0.2, -1.0, -1.0, 1.0, 0.2])
    
    # Compute lead-specific mean scores from training data
    vals_F, vals_P = [], []
    for s in training_subjects:
        for cond in ['control', 'intervention']:
            vals_F.append(float(np.mean(s[cond]['F']['bands'] @ w)))
            vals_P.append(float(np.mean(s[cond]['P']['bands'] @ w)))
    
    # F-P offset: how much higher F lead scores than P lead on average
    offset_FP = float(np.mean(vals_F) - np.mean(vals_P))
    
    return {
        'w': w,
        'offset_FP': offset_FP,
    }

def predict(state, a, b):
    """
    Predict which recording (a or b) is from the intervention night.
    a and b have different leads (one F=Fpz-Cz, one P=Pz-Oz).
    
    Returns a positive number if a is predicted to be intervention,
    negative if b is predicted to be intervention.
    abs value <= 1e-12 is treated as a tie.
    """
    w = state['w']
    offset_FP = state['offset_FP']
    
    # Compute raw score for each recording: mean over epochs of w^T band_vector
    score_a = float(np.mean(a['bands'] @ w))
    score_b = float(np.mean(b['bands'] @ w))
    
    # Apply lead-specific offset correction so scores are comparable across leads
    # offset_FP = E[score | lead=F] - E[score | lead=P]
    # Subtract each recording's lead mean from its score before comparing
    lead_a = a['lead']
    lead_b = b['lead']
    
    if lead_a == 'F' and lead_b == 'P':
        # a has F lead (inflated by offset_FP/2), b has P lead (deflated by offset_FP/2)
        corrected_a = score_a - offset_FP / 2
        corrected_b = score_b + offset_FP / 2
    elif lead_a == 'P' and lead_b == 'F':
        # b has F lead (inflated by offset_FP/2), a has P lead (deflated by offset_FP/2)
        corrected_a = score_a + offset_FP / 2
        corrected_b = score_b - offset_FP / 2
    else:
        # Same lead (not expected at prediction time, but handle gracefully)
        corrected_a = score_a
        corrected_b = score_b
    
    return float(corrected_a - corrected_b)
