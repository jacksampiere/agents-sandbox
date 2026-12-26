
import numpy as np

def fit(training_subjects):
    """
    Fit state from training subjects.
    Computes lead-specific statistics of the sigma-theta band score
    (ln sigma power - ln theta power) for calibration and diagnostics.
    """
    lead_stats = {}
    for lead in ['F', 'P']:
        ctrl_scores = []
        intv_scores = []
        for s in training_subjects:
            if lead not in s['control'] or lead not in s['intervention']:
                continue
            cb = s['control'][lead]['bands'].mean(axis=0)
            ib = s['intervention'][lead]['bands'].mean(axis=0)
            ctrl_scores.append(float(cb[3] - cb[1]))
            intv_scores.append(float(ib[3] - ib[1]))
        all_scores = ctrl_scores + intv_scores
        lead_stats[lead] = {
            'mean': float(np.mean(all_scores)),
            'std': float(np.std(all_scores)) + 1e-12,
            'ctrl_mean': float(np.mean(ctrl_scores)) if ctrl_scores else 0.0,
            'intv_mean': float(np.mean(intv_scores)) if intv_scores else 0.0,
        }
    return {'lead_stats': lead_stats}


def predict(state, a, b):
    """
    Given two recording dicts (different leads, same subject, one control one
    intervention, in unknown order), return a finite signed number that is
    positive if a is the intervention night and negative if b is the
    intervention night. Absolute value <= 1e-12 is treated as a tie.

    Method: sigma-theta score = mean(ln sigma band power) - mean(ln theta band
    power) across all epochs. The intervention night consistently shows higher
    sigma (12-16 Hz, sleep spindle range) and lower theta (4-8 Hz) power than
    the control night, independent of lead (Fpz-Cz vs Pz-Oz) for the same
    subject.
    """
    def sigma_theta(rec):
        # bands columns: delta(0.5-4), theta(4-8), alpha(8-12), sigma(12-16), beta(16-25)
        # already in natural log units
        bands = rec['bands'].mean(axis=0)
        return float(bands[3] - bands[1])  # sigma - theta

    sa = sigma_theta(a)
    sb = sigma_theta(b)

    score = sa - sb
    if score == 0.0:
        return 1e-13  # break ties toward a
    return float(score)
