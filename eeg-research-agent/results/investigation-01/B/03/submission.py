
import numpy as np

def fit(training_subjects):
    """
    Fit model on training subjects.
    
    Strategy: Normalize the sigma-theta band-power contrast (ln sigma - ln theta)
    per lead using the training control distribution. At prediction time, convert
    each recording's feature to a z-score relative to that lead's control mean/std,
    then classify whichever recording has the higher z-score as the intervention night.
    
    Rationale: Intervention nights show robustly higher sigma (12-16 Hz, sleep-spindle
    band) and lower theta (4-8 Hz) band power across all 16 training subjects and both
    leads. Because absolute power levels differ between leads (Fpz-Cz vs Pz-Oz), raw
    band power cannot be compared across leads; normalising per-lead within-training-set
    removes that offset and makes the score comparable.
    """
    state = {}
    
    for lead in ['F', 'P']:
        ctrl_feats = []
        intv_feats = []
        for s in training_subjects:
            b_ctrl = s['control'][lead]['bands'].mean(axis=0)
            b_intv = s['intervention'][lead]['bands'].mean(axis=0)
            # bands index: 0=delta(0.5-4), 1=theta(4-8), 2=alpha(8-12),
            #              3=sigma(12-16), 4=beta(16-25); values are ln(power)
            # Feature: sigma - theta contrast
            ctrl_feats.append(float(b_ctrl[3] - b_ctrl[1]))
            intv_feats.append(float(b_intv[3] - b_intv[1]))
        
        ctrl_arr = np.array(ctrl_feats)
        intv_arr = np.array(intv_feats)
        
        state[f'ctrl_mean_{lead}'] = float(ctrl_arr.mean())
        state[f'ctrl_std_{lead}']  = float(ctrl_arr.std() + 1e-8)
        state[f'intv_mean_{lead}'] = float(intv_arr.mean())
        state[f'intv_std_{lead}']  = float(intv_arr.std() + 1e-8)
    
    return state


def predict(state, a, b):
    """
    Identify the intervention night.
    
    Parameters
    ----------
    state : dict  output of fit()
    a, b  : recording dicts (different leads, unknown condition order)
    
    Returns
    -------
    float  positive  -> a is the intervention night
           negative  -> b is the intervention night
           |value| <= 1e-12  -> tie
    """
    def z_score(rec):
        """z-score of sigma-theta feature relative to training control distribution."""
        lead = rec['lead']
        b_mean = rec['bands'].mean(axis=0)          # shape (5,) ln-power per band
        feat   = float(b_mean[3] - b_mean[1])       # sigma minus theta

        mu  = state[f'ctrl_mean_{lead}']
        sig = state[f'ctrl_std_{lead}']
        return (feat - mu) / sig

    return z_score(a) - z_score(b)
