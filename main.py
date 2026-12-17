"""Educational credit risk demo; no automated lending decision."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import os
import joblib
import pandas as pd
import shap
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, model_validator
from model_utils import probability, explain

ROOT=Path(__file__).resolve().parent
@asynccontextmanager
async def lifespan(app):
    # Only load a locally generated, trusted artifact, never an uploaded pickle.
    bundle=joblib.load(Path(os.environ.get('MODEL_PATH',ROOT/'artifacts/credit_risk_bundle.joblib')))
    if bundle['model_type']!='pre_pricing': raise RuntimeError('Unexpected model type')
    app.state.bundle=bundle
    app.state.explainer=shap.TreeExplainer(bundle['pipeline'].named_steps['classifier'])
    yield
app=FastAPI(title='Credit risk research demo',lifespan=lifespan)

class LoanApplication(BaseModel):
    model_config=ConfigDict(extra='forbid',allow_inf_nan=False)
    person_age:int=Field(ge=18,le=100)
    person_income:float=Field(gt=0,le=6_000_000)
    person_home_ownership:Literal['RENT','MORTGAGE','OWN','OTHER']
    person_emp_length:float|None=Field(default=None,ge=0,le=100)
    loan_intent:Literal['PERSONAL','EDUCATION','MEDICAL','VENTURE','HOMEIMPROVEMENT','DEBTCONSOLIDATION']
    loan_amnt:float=Field(gt=0,le=35_000)
    cb_person_default_on_file:Literal['N','Y']
    cb_person_cred_hist_length:int=Field(ge=0,le=100)
    @model_validator(mode='after')
    def check_history(self):
        if self.person_emp_length is not None and self.person_emp_length>self.person_age:
            raise ValueError('Employment length cannot exceed age')
        if self.cb_person_cred_hist_length>self.person_age:
            raise ValueError('Credit history cannot exceed age')
        return self

@app.get('/health')
def health():
    return {'ready':True,'model_version':app.state.bundle['model_version']}

@app.post('/predict')
def predict(data:LoanApplication):
    row=data.model_dump()
    row['loan_percent_income']=row['loan_amnt']/row['person_income']
    if row['person_emp_length'] is None: row['person_emp_length']=float('nan')
    X=pd.DataFrame([row])
    bundle=app.state.bundle
    p=float(probability(bundle,X)[0]);t=float(bundle['threshold']);pred=int(p>=t)
    explanation=explain(bundle,X,app.state.explainer)
    warnings=[]
    if row['loan_percent_income']>.83 or row['person_income']<4000 or row['loan_amnt']<500 or row['cb_person_cred_hist_length']>30:
        warnings.append('Some inputs are outside the observed dataset ranges; this prediction may be unreliable.')
    return {'default_probability':p,'default_prediction':pred,'threshold':t,
            'Result':'High Risk' if pred else 'Low Risk','model_version':bundle['model_version'],
            'explanation':explanation,'warnings':warnings,
            'notice':'Educational demonstration only; not a lending decision. SHAP contributions are associations, not causal effects.'}

app.mount('/',StaticFiles(directory=ROOT/'static',html=True),name='static')
