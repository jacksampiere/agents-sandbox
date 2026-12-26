
import numpy as np

def fit(training_subjects):
    """
    Fit lead-specific and stage-specific calibration parameters.
    Returns state with sigma-theta offsets per lead.
    """
    # Compute mean sigma-theta score per lead (both conditions combined) for calibration
    # and control-only stage means for stage-specific reference
    
    lead_scores = {'F': [], 'P': []}
    ctrl_stage_scores = {'F': {}, 'P': {}}
    
    for lead in ['F', 'P']:
        for stage in ['N1', 'N2', 'N3', 'REM']:
            ctrl_stage_scores[lead][stage] = []
    
    for s in training_subjects:
        for cond in ['control', 'intervention']:
            for lead in ['F', 'P']:
                rec = s[cond][lead]
                bands = rec['bands']
                stage_arr = rec['stage']
                
                # Overall sigma-theta scores
                sc = np.mean(bands[:, 3] - bands[:, 1])
                lead_scores[lead].append(float(sc))
                
                # Per-stage scores (control only)
                if cond == 'control':
                    for stg in ['N1', 'N2', 'N3', 'REM']:
                        mask = stage_arr == stg
                        if mask.sum() > 0:
                            stg_sc = float(np.mean(bands[mask, 3] - bands[mask, 1]))
                            ctrl_stage_scores[lead][stg].append(stg_sc)
    
    # Compute mean per lead
    mean_lead = {
        'F': float(np.mean(lead_scores['F'])) if lead_scores['F'] else 0.0,
        'P': float(np.mean(lead_scores['P'])) if lead_scores['P'] else 0.0,
    }
    
    # Compute control-only stage means per lead
    ctrl_stage_mean = {}
    for lead in ['F', 'P']:
        ctrl_stage_mean[lead] = {}
        for stg in ['N1', 'N2', 'N3', 'REM']:
            vals = ctrl_stage_scores[lead][stg]
            ctrl_stage_mean[lead][stg] = float(np.mean(vals)) if vals else 0.0
    
    return {
        'mean_lead': mean_lead,
        'ctrl_stage_mean': ctrl_stage_mean,
    }

def predict(state, a, b):
    """
    Predict which recording is the intervention night.
    Returns positive if a is intervention, negative if b is intervention.
    
    Strategy: use sigma (12-16Hz band) minus theta (4-8Hz band) = bands[:,3] - bands[:,1].
    This score is higher in intervention nights due to spindle enhancement.
    When N2 sleep is present in a recording, use only N2 epochs for maximum signal.
    """
    def compute_score(rec):
        bands = rec['bands']
        stage = rec['stage']
        
        if len(bands) == 0:
            return 0.0
        
        # Prioritize N2 epochs (sleep spindles most prominent, clearest intervention signal)
        mask_N2 = stage == 'N2'
        if mask_N2.sum() >= 5:
            return float(np.mean(bands[mask_N2, 3] - bands[mask_N2, 1]))
        
        # Fall back to NREM if too few N2
        mask_NREM = (stage == 'N2') | (stage == 'N3')
        if mask_NREM.sum() >= 3:
            return float(np.mean(bands[mask_NREM, 3] - bands[mask_NREM, 1]))
        
        # Fall back to all stages
        return float(np.mean(bands[:, 3] - bands[:, 1]))
    
    sa = compute_score(a)
    sb = compute_score(b)
    
    return sa - sb
