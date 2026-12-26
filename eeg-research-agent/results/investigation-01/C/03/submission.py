
import numpy as np

def fit(training_subjects):
    """
    Learn lead-specific offsets for sigma-theta (sigma band - theta band) 
    in N2 sleep stages from training data.
    
    The sigma band (12-16 Hz) contains sleep spindle activity. The intervention
    consistently elevates sigma power in N2 sleep relative to theta power,
    and this effect is comparable across leads once lead-specific offsets are removed.
    """
    # Compute sigma-theta N2 values by lead
    lead_values = {'F': [], 'P': []}
    
    for s in training_subjects:
        for cond in ['control', 'intervention']:
            for lead in ['F', 'P']:
                rec = s[cond][lead]
                m = rec['stage'] == 'N2'
                if m.sum() >= 5:
                    val = rec['bands'][m, 3].mean() - rec['bands'][m, 1].mean()
                    lead_values[lead].append(val)
    
    # Lead offsets: adjust to common reference (F = 0)
    mean_F = np.mean(lead_values['F']) if lead_values['F'] else 0.0
    mean_P = np.mean(lead_values['P']) if lead_values['P'] else 0.0
    
    state = {
        'lead_offset_F': 0.0,
        'lead_offset_P': mean_P - mean_F,  # typically negative: P sigma-theta lower than F
    }
    return state

def predict(state, a, b):
    """
    Predict which recording is the intervention night.
    Returns positive if a is intervention, negative if b is intervention.
    
    Uses N2 sigma-theta band ratio (log sigma power minus log theta power),
    adjusted for the learned lead-specific offset.
    Intervention nights show consistently higher sigma-theta in N2 sleep
    regardless of which lead is used.
    """
    def sigma_theta_N2(rec):
        m = rec['stage'] == 'N2'
        if m.sum() < 5:
            # Fallback: use all stages if insufficient N2 epochs
            m = np.ones(len(rec['stage']), dtype=bool)
        # bands index: 0=delta, 1=theta, 2=alpha, 3=sigma, 4=beta
        # sigma (12-16 Hz) minus theta (4-8 Hz): captures spindle enrichment
        return rec['bands'][m, 3].mean() - rec['bands'][m, 1].mean()
    
    lead_offset = {'F': state['lead_offset_F'], 'P': state['lead_offset_P']}
    
    score_a = sigma_theta_N2(a) - lead_offset.get(a['lead'], 0.0)
    score_b = sigma_theta_N2(b) - lead_offset.get(b['lead'], 0.0)
    
    return float(score_a - score_b)
