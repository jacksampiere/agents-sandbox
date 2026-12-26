
import numpy as np

def fit(training_subjects):
    """Fit lead-specific calibration statistics using N2 sigma-theta scoring."""
    F_n2_scores = []
    P_n2_scores = []
    F_all_scores = []
    P_all_scores = []
    
    for s in training_subjects:
        for cond in ['control', 'intervention']:
            for lead, agg_n2, agg_all in [('F', F_n2_scores, F_all_scores), 
                                           ('P', P_n2_scores, P_all_scores)]:
                rec = s[cond][lead]
                # sigma-theta score (bands[:,3] - bands[:,1])
                m_n2 = rec['stage'] == 'N2'
                all_score = np.mean(rec['bands'][:, 3] - rec['bands'][:, 1])
                agg_all.append(all_score)
                if m_n2.sum() > 0:
                    n2_score = np.mean(rec['bands'][m_n2, 3] - rec['bands'][m_n2, 1])
                    agg_n2.append(n2_score)
                else:
                    agg_n2.append(all_score)
    
    state = {
        'F_mean_n2': float(np.mean(F_n2_scores)),
        'P_mean_n2': float(np.mean(P_n2_scores)),
        'F_mean_all': float(np.mean(F_all_scores)),
        'P_mean_all': float(np.mean(P_all_scores)),
    }
    return state

def predict(state, a, b):
    """Predict which recording is from the intervention night.
    
    Uses N2-epoch sigma-theta score with lead-specific calibration.
    Returns positive if a is intervention, negative if b is intervention.
    """
    def score(rec):
        bands = rec['bands']
        stage = rec['stage']
        lead = rec['lead']
        
        m_n2 = stage == 'N2'
        
        if m_n2.sum() > 0:
            raw_score = np.mean(bands[m_n2, 3] - bands[m_n2, 1])
            mean_score = state[f'{lead}_mean_n2']
        else:
            raw_score = np.mean(bands[:, 3] - bands[:, 1])
            mean_score = state[f'{lead}_mean_all']
        
        return float(raw_score - mean_score)
    
    return float(score(a) - score(b))
