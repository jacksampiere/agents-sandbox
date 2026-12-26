
import numpy as np

def fit(training_subjects):
    """Fit lead-specific offset for calibrated sigma-theta-alpha+beta score."""
    # Band indices: 0=delta(0.5-4), 1=theta(4-8), 2=alpha(8-12), 3=sigma(12-16), 4=beta(16-25)
    # Score = sigma - theta - alpha + 0.25*delta + 0.25*beta
    # Intervention increases sigma (spindles), decreases theta and alpha.
    w = np.array([0.25, -1.0, -1.0, 1.0, 0.25])
    
    # Compute lead-specific population means from training data (all conditions pooled).
    # This offset corrects for systematic differences between leads F (Fpz-Cz) and P (Pz-Oz).
    lead_offsets = {}
    for lead in ['F', 'P']:
        vals = []
        for s in training_subjects:
            for cond in ['control', 'intervention']:
                b = s[cond][lead]['bands']
                vals.append(np.mean(b @ w))
        lead_offsets[lead] = float(np.mean(vals))
    
    return {'w': w, 'lead_offsets': lead_offsets}


def predict(state, a, b):
    """
    Predict which recording (a or b) is from the intervention night.
    Returns a positive finite number if a is intervention, negative if b is intervention.
    """
    w = state['w']
    lead_offsets = state['lead_offsets']
    
    lead_a = a['lead']
    lead_b = b['lead']
    
    # Compute mean weighted band score over all retained epochs in the window
    score_a = float(np.mean(a['bands'] @ w))
    score_b = float(np.mean(b['bands'] @ w))
    
    # Subtract lead-specific population mean to remove inter-lead bias
    cal_a = score_a - lead_offsets.get(lead_a, 0.0)
    cal_b = score_b - lead_offsets.get(lead_b, 0.0)
    
    # Positive means a is more likely intervention
    return cal_a - cal_b
