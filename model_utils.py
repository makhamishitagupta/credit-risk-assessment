"""Shared prediction and exact calibrated-log-odds SHAP utilities."""
import numpy as np
from scipy.special import expit

NUM = ['person_age','person_income','person_emp_length','loan_amnt','loan_percent_income','cb_person_cred_hist_length']
CAT = ['person_home_ownership','loan_intent','cb_person_default_on_file']
BASE = NUM + CAT

def raw_margin(pipe, X):
    return pipe.named_steps['classifier'].predict(pipe.named_steps['preprocessor'].transform(X), output_margin=True)

def probability(bundle, X):
    m = raw_margin(bundle['pipeline'], X[bundle['features']])
    return bundle['calibrator'].predict_proba(m.reshape(-1, 1))[:, 1]

def explain(bundle, X, explainer):
    pipe = bundle['pipeline']
    pre = pipe.named_steps['preprocessor']
    transformed = pre.transform(X[bundle['features']])
    values = np.asarray(explainer.shap_values(transformed))[0]
    expected = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    a = float(bundle['calibrator'].coef_[0,0])
    b = float(bundle['calibrator'].intercept_[0])
    names = pre.get_feature_names_out()
    # Group one-hot contributions back into original fields.
    contributions = {f:0.0 for f in bundle['features']}
    for name, v in zip(names, values):
        original = name.split('__',1)[1]
        field = next(f for f in sorted(bundle['features'], key=len, reverse=True) if original == f or original.startswith(f+'_'))
        contributions[field] += float(a*v)
    baseline = a*expected+b
    log_odds = baseline+sum(contributions.values())
    return {'unit':'calibrated_log_odds','baseline':baseline,'log_odds':log_odds,
            'reconstructed_probability':float(expit(log_odds)),
            'contributions':[{'feature':f,'value':v} for f,v in sorted(contributions.items(), key=lambda kv:abs(kv[1]), reverse=True)]}
