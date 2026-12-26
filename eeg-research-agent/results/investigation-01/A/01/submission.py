
import numpy as np

def fit(training_subjects):
    """Fit model from labeled training subjects.
    
    Computes per-lead mean and standard deviation of the sigma-theta band-power
    contrast (log-power difference: sigma band 12-16 Hz minus theta band 4-8 Hz).
    These statistics are used to z-score recordings at prediction time, making
    the score comparable across the two leads (Fpz-Cz and Pz-Oz).
    """
    scores = {'F': [], 'P': []}
    for s in training_subjects:
        for cond in ['control', 'intervention']:
            for lead in ['F', 'P']:
                rec = s[cond][lead]
                b = np.mean(rec['bands'], axis=0)
                sc = b[3] - b[1]  # sigma (bands[:,3]) - theta (bands[:,1])
                scores[lead].append(sc)
    
    state = {
        'lead_mean': {lead: np.mean(scores[lead]) for lead in ['F', 'P']},
        'lead_std':  {lead: np.std(scores[lead]) + 1e-10 for lead in ['F', 'P']},
    }
    return state


def predict(state, a, b):
    """Predict which recording is from the intervention night.
    
    Returns a finite signed scalar:
      positive  -> a is the intervention recording
      negative  -> b is the intervention recording
      |value| <= 1e-12 -> tie (not expected in practice)
    
    Strategy: compute the sigma-theta log-power contrast for each recording,
    z-score it relative to the per-lead training distribution, and return the
    difference (a_z - b_z).  The intervention night consistently shows higher
    sigma (12-16 Hz, sleep-spindle band) and lower theta (4-8 Hz) relative to
    the control night, with the effect present at both leads and across all
    sleep stages.
    """
    def sigma_theta_score(rec):
        b_arr = np.mean(rec['bands'], axis=0)
        return float(b_arr[3] - b_arr[1])  # sigma - theta

    lead_mean = state['lead_mean']
    lead_std  = state['lead_std']

    fallback_mean = float(np.mean(list(lead_mean.values())))
    fallback_std  = float(np.mean(list(lead_std.values())))

    a_lead = a['lead']
    b_lead = b['lead']

    a_sc = sigma_theta_score(a)
    b_sc = sigma_theta_score(b)

    a_m = lead_mean.get(a_lead, fallback_mean)
    a_s = lead_std.get(a_lead,  fallback_std)
    b_m = lead_mean.get(b_lead, fallback_mean)
    b_s = lead_std.get(b_lead,  fallback_std)

    a_z = (a_sc - a_m) / a_s
    b_z = (b_sc - b_m) / b_s

    return float(a_z - b_z)
