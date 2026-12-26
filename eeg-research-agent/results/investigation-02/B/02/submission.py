
import numpy as np

def fit(training_subjects):
    """
    Fit lead-specific calibration parameters from training subjects.
    Returns: state dict with per-lead mean N2 sigma-theta scores.
    """
    scores_F = []
    scores_P = []

    for s in training_subjects:
        for cond in ['control', 'intervention']:
            for lead, lst in [('F', scores_F), ('P', scores_P)]:
                rec = s[cond][lead]
                n2_mask = rec['stage'] == 'N2'
                if n2_mask.sum() > 0:
                    score = np.mean(rec['bands'][n2_mask, 3] - rec['bands'][n2_mask, 1])
                else:
                    score = np.mean(rec['bands'][:, 3] - rec['bands'][:, 1])
                lst.append(score)

    state = {
        'mu_F': float(np.mean(scores_F)),
        'mu_P': float(np.mean(scores_P)),
    }
    return state


def predict(state, a, b):
    """
    Predict which recording (a or b) is the intervention night.
    Returns a positive number if a is intervention, negative if b is intervention.
    """
    mu_map = {'F': state['mu_F'], 'P': state['mu_P']}

    def get_score(rec):
        lead = rec['lead']
        stage = rec['stage']
        bands = rec['bands']

        # Prefer N2 epochs (spindle-rich); fall back gracefully
        n2_mask = stage == 'N2'
        n2_count = int(n2_mask.sum())

        if n2_count >= 3:
            score = float(np.mean(bands[n2_mask, 3] - bands[n2_mask, 1]))
        elif n2_count > 0:
            # Soft blend toward all-stage score when N2 is sparse
            n2_score = float(np.mean(bands[n2_mask, 3] - bands[n2_mask, 1]))
            all_score = float(np.mean(bands[:, 3] - bands[:, 1]))
            weight = n2_count / 3.0
            score = weight * n2_score + (1.0 - weight) * all_score
        else:
            score = float(np.mean(bands[:, 3] - bands[:, 1]))

        # Subtract lead-specific mean learned from training data
        score -= mu_map.get(lead, 0.0)
        return score

    score_a = get_score(a)
    score_b = get_score(b)
    return float(score_a - score_b)
