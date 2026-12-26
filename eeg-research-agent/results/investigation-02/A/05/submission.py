
import numpy as np

def fit(training_subjects):
    """Fit lead calibration from training subjects.
    
    Learns the population-mean sigma-theta score for each lead (F and P)
    so that at predict time we can subtract the lead-specific baseline,
    correcting for systematic amplitude differences between Fpz-Cz (F)
    and Pz-Oz (P) leads.
    """
    scores_F = []
    scores_P = []
    for s in training_subjects:
        for cond in ['control', 'intervention']:
            for lead, lst in [('F', scores_F), ('P', scores_P)]:
                rec = s[cond][lead]
                stages = rec['stage']
                bands = rec['bands']
                mask = np.array([st in {'N1', 'N2', 'N3', 'REM'} for st in stages])
                if mask.sum() > 0:
                    lst.append(bands[mask, 3].mean() - bands[mask, 1].mean())
    
    mu_F = float(np.mean(scores_F)) if scores_F else 0.0
    mu_P = float(np.mean(scores_P)) if scores_P else 0.0
    
    return {'mu_F': mu_F, 'mu_P': mu_P}


def predict(state, a, b):
    """Predict which of a or b is the intervention night.
    
    Returns a positive number if a is intervention, negative if b is intervention.
    
    Scores each recording by mean ln(sigma power 12-16 Hz) - mean ln(theta power 4-8 Hz)
    across retained sleep epochs, then subtracts a lead-specific population mean
    learned during fit() to correct for systematic differences between the F
    (Fpz-Cz) and P (Pz-Oz) leads.
    """
    mu_F = state['mu_F']
    mu_P = state['mu_P']

    def score_rec(rec):
        stages = rec['stage']
        bands = rec['bands']
        mask = np.array([st in {'N1', 'N2', 'N3', 'REM'} for st in stages])
        if mask.sum() == 0:
            return np.nan
        return bands[mask, 3].mean() - bands[mask, 1].mean()

    def lead_mu(lead):
        return mu_F if lead == 'F' else mu_P

    sa = score_rec(a)
    sb = score_rec(b)

    if np.isnan(sa) and np.isnan(sb):
        return 0.0
    if np.isnan(sa):
        return -1.0
    if np.isnan(sb):
        return 1.0

    # Subtract lead-specific population mean before comparing
    cal_a = sa - lead_mu(a['lead'])
    cal_b = sb - lead_mu(b['lead'])

    return float(cal_a - cal_b)
