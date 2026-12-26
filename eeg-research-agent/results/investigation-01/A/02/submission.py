
import numpy as np

def fit(training_subjects):
    """
    Fit lead-specific score distributions from training data.
    
    The discriminative feature is the N2-epoch-averaged spindle-to-slow-wave
    ratio: sigma (12-16 Hz) minus delta (0.5-4 Hz) minus theta (4-8 Hz),
    computed from the pre-computed log-band-power (bands) array.
    
    Lead-specific z-score normalization is required because Fpz-Cz (F) and
    Pz-Oz (P) have systematically different absolute power distributions.
    """
    F_scores = []
    P_scores = []
    
    for s in training_subjects:
        for cond in ['control', 'intervention']:
            for lead_key, score_list in [('F', F_scores), ('P', P_scores)]:
                rec = s[cond][lead_key]
                stage_arr = np.array(rec['stage'])
                bands_arr = np.array(rec['bands'])
                mask = stage_arr == 'N2'
                if mask.sum() > 0:
                    b = bands_arr[mask].mean(axis=0)
                    # sigma(index 3) - delta(index 0) - theta(index 1)
                    score_list.append(float(b[3] - b[0] - b[1]))
                else:
                    score_list.append(0.0)
    
    F_arr = np.array(F_scores)
    P_arr = np.array(P_scores)
    
    state = {
        'F_mean': float(np.mean(F_arr)),
        'F_std': float(np.std(F_arr)),
        'P_mean': float(np.mean(P_arr)),
        'P_std': float(np.std(P_arr)),
    }
    return state


def predict(state, a, b):
    """
    Return a finite signed number: positive if a is the intervention night,
    negative if b is the intervention night.
    
    Computes the N2 sigma-minus-slow-wave score for each recording, then
    z-standardises by the lead-specific training distribution. The recording
    with the higher z-score is classified as the intervention night.
    """
    def n2_score(rec):
        """sigma - delta - theta averaged over N2 epochs (ln power units)."""
        stage_arr = np.array(rec['stage'])
        bands_arr = np.array(rec['bands'])
        mask = stage_arr == 'N2'
        if mask.sum() > 0:
            b = bands_arr[mask].mean(axis=0)
            # bands indices: 0=delta, 1=theta, 2=alpha, 3=sigma, 4=beta
            return float(b[3] - b[0] - b[1])
        return 0.0
    
    def z_norm(s, lead):
        """Normalise score by lead-specific training distribution."""
        if lead == 'F':
            return (s - state['F_mean']) / (state['F_std'] + 1e-15)
        else:
            return (s - state['P_mean']) / (state['P_std'] + 1e-15)
    
    lead_a = a['lead']
    lead_b = b['lead']
    
    sa = n2_score(a)
    sb = n2_score(b)
    
    za = z_norm(sa, lead_a)
    zb = z_norm(sb, lead_b)
    
    result = za - zb
    
    # Avoid exact tie (abs <= 1e-12 counts as tie per spec)
    if abs(result) <= 1e-12:
        result = 1e-11  # default: call a intervention
    
    return float(result)
