
import numpy as np

def fit(training_subjects):
    """
    Learn intervention direction from training subjects using spectral band ratios.
    Key finding: intervention night shows lower slow/fast power ratios (theta, delta, alpha
    relative to beta) consistently across both EEG leads.
    """
    state = {}
    
    for lead in ['F', 'P']:
        int_rats = np.array([_log_ratios(s['intervention'][lead]) for s in training_subjects])
        ctrl_rats = np.array([_log_ratios(s['control'][lead]) for s in training_subjects])
        
        diff = int_rats.mean(0) - ctrl_rats.mean(0)
        all_rats = np.concatenate([int_rats, ctrl_rats], axis=0)
        mean_r = all_rats.mean(0)
        std_r = all_rats.std(0) + 1e-8
        
        state[f'lead_{lead}'] = {
            'mean': mean_r,
            'std': std_r,
            'direction': diff  # intervention direction (all negative = lower ratios)
        }
    
    # Cross-lead combined direction (fallback)
    int_rats_all = np.concatenate([
        np.array([_log_ratios(s['intervention']['F']) for s in training_subjects]),
        np.array([_log_ratios(s['intervention']['P']) for s in training_subjects])
    ])
    ctrl_rats_all = np.concatenate([
        np.array([_log_ratios(s['control']['F']) for s in training_subjects]),
        np.array([_log_ratios(s['control']['P']) for s in training_subjects])
    ])
    combined_diff = int_rats_all.mean(0) - ctrl_rats_all.mean(0)
    state['combined_direction'] = combined_diff
    
    return state


def predict(state, a, b):
    """
    Returns positive finite number if a is the intervention night,
    negative if b is the intervention night.
    Uses lead-normalised spectral ratio scoring.
    """
    lead_a = a['lead']
    lead_b = b['lead']
    
    ratios_a = _log_ratios(a)
    ratios_b = _log_ratios(b)
    
    info_a = state.get(f'lead_{lead_a}')
    info_b = state.get(f'lead_{lead_b}')
    
    if info_a is not None and info_b is not None:
        z_a = (ratios_a - info_a['mean']) / info_a['std']
        z_b = (ratios_b - info_b['mean']) / info_b['std']
        direction_a = info_a['direction']
        direction_b = info_b['direction']
        # Project z-scores onto intervention direction (all components negative for intervention)
        score_a = np.dot(z_a, direction_a)
        score_b = np.dot(z_b, direction_b)
    else:
        direction = state['combined_direction']
        score_a = np.dot(ratios_a, direction)
        score_b = np.dot(ratios_b, direction)
    
    # score more negative = more intervention-like
    # return positive when a is more intervention-like
    result = float(score_b - score_a)
    
    # Ensure non-zero return
    if result == 0.0:
        result = 1e-13
    return result


def _log_ratios(rec):
    """
    Compute log-power band ratios that serve as lead-independent intervention markers.
    Intervention night: lower slow/fast ratios across bands.
    Band edges: 0.5, 4, 8, 12, 16, 25 Hz -> delta, theta, alpha, beta, gamma
    Indices:                                     0      1     2     3    4
    """
    b = np.mean(rec['bands'], axis=0)
    return np.array([
        b[1] - b[3],  # theta / beta  (most reliable, 100% sign consistency)
        b[0] - b[3],  # delta / beta
        b[1] - b[4],  # theta / gamma
        b[2] - b[3],  # alpha / beta
        b[1] - b[2],  # theta / alpha
    ])
