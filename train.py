"""Reproducible internal evaluation; original dataset is already historically inspected."""
import argparse, hashlib, json, platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn, xgboost, joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, ParameterSampler
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_score,
 recall_score, f1_score, accuracy_score, confusion_matrix, brier_score_loss, log_loss, precision_recall_curve)
from xgboost import XGBClassifier
from model_utils import NUM,CAT,BASE,raw_margin,probability
ROOT=Path(__file__).resolve().parent
SEED=671
TARGET='loan_status'

def clean(raw):
    df=raw.drop_duplicates().copy()
    df=df[df.person_age.between(18,100)&(df.person_income>0)&(df.loan_amnt>0)&
          (df.person_emp_length.isna()|((df.person_emp_length>=0)&(df.person_emp_length<=df.person_age)))&
          (df.cb_person_cred_hist_length>=0)&(df.loan_int_rate.isna()|(df.loan_int_rate>=0))]
    df=df[df[TARGET].isin([0,1])].copy()
    df['loan_percent_income']=df.loan_amnt/df.person_income
    return df.reset_index(drop=True)

def preprocess(num,cat,scale=False):
    n=[('impute',SimpleImputer(strategy='median'))]
    if scale: n.append(('scale',StandardScaler()))
    return ColumnTransformer([('num',Pipeline(n),num),
        ('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),
                         ('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat)])

def pipe_for(num,cat,params,y):
    return Pipeline([('preprocessor',preprocess(num,cat)),('classifier',
        XGBClassifier(objective='binary:logistic',eval_metric='logloss',tree_method='hist',
            random_state=SEED,n_jobs=2,scale_pos_weight=float((y==0).sum()/(y==1).sum()),**params))])

def metrics(y,p,t):
    pred=(p>=t).astype(int)
    return dict(threshold=float(t),accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),
      recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),
      roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),
      brier=brier_score_loss(y,p),log_loss=log_loss(y,p),confusion_matrix=confusion_matrix(y,pred,labels=[0,1]).tolist())

def select_threshold(y,p):
    precision,recall,thresholds=precision_recall_curve(y,p)
    f1=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    return float(thresholds[np.argmax(f1)])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=ROOT/'credit_risk_dataset.csv')
    parser.add_argument('--out',type=Path,default=ROOT/'artifacts')
    parser.add_argument('--candidates',type=int,default=6)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(args.data);df=clean(raw);y=df[TARGET]
    # Identical pre-pricing feature vectors cannot cross partitions, even with conflicting labels.
    groups=pd.util.hash_pandas_object(df[BASE],index=False)
    splitter=StratifiedGroupKFold(n_splits=10,shuffle=True,random_state=SEED)
    folds=np.full(len(df),-1)
    for i,(_,idx) in enumerate(splitter.split(df,y,groups)): folds[idx]=i
    parts={'train':np.flatnonzero(folds>=4),'calibration':np.flatnonzero(folds==2),
           'threshold':np.flatnonzero(folds==3),'test':np.flatnonzero(folds<2)}
    for a,ix in parts.items():
        for b,jx in parts.items():
            if a!=b: assert set(groups.iloc[ix]).isdisjoint(groups.iloc[jx])
    tr,ca,va,te=[parts[k] for k in ('train','calibration','threshold','test')]
    report={'dataset_sha256':hashlib.sha256(args.data.read_bytes()).hexdigest(),'raw_rows':len(raw),'clean_rows':len(df),
            'exact_duplicates_removed':int(raw.duplicated().sum()),'seed':SEED,'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'xgboost':xgboost.__version__},
            'split':{k:{'rows':len(ix),'defaults':int(y.iloc[ix].sum())} for k,ix in parts.items()},'models':{}}
    params=list(ParameterSampler({'n_estimators':[150,250,350],'max_depth':[3,5,6],
                'learning_rate':[.05,.1,.15],'subsample':[.8,1.0],'colsample_bytree':[.8,1.0],
                'min_child_weight':[1,3,5]},n_iter=args.candidates,random_state=SEED))
    cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED)
    cv_splits=list(cv.split(df.iloc[tr],y.iloc[tr],groups.iloc[tr]))
    for name,num,cat in [('pre_pricing',NUM,CAT),('known_loan_terms',NUM+['loan_int_rate'],CAT+['loan_grade'])]:
        features=num+cat;X=df[features]
        scores=[]
        for params_i in params:
            fold_scores=[]
            for fit_i,eval_i in cv_splits:
                fit,ev=tr[fit_i],tr[eval_i]
                model=pipe_for(num,cat,params_i,y.iloc[fit]);model.fit(X.iloc[fit],y.iloc[fit])
                fold_scores.append(average_precision_score(y.iloc[ev],model.predict_proba(X.iloc[ev])[:,1]))
            scores.append(float(np.mean(fold_scores)))
        best=params[int(np.argmax(scores))]
        model=pipe_for(num,cat,best,y.iloc[tr]);model.fit(X.iloc[tr],y.iloc[tr])
        # Platt-style sigmoid fitted only on dedicated calibration rows, using native raw margins.
        cal=LogisticRegression(C=1e6,solver='lbfgs',max_iter=1000)
        cal.fit(raw_margin(model,X.iloc[ca]).reshape(-1,1),y.iloc[ca])
        bundle={'pipeline':model,'calibrator':cal,'features':features,'model_version':'audit-v1','model_type':name}
        t=select_threshold(y.iloc[va],probability(bundle,X.iloc[va]));bundle['threshold']=t
        test_p=probability(bundle,X.iloc[te])
        report['models'][name]={'best_params':best,'cv_average_precision':max(scores),
            'validation':metrics(y.iloc[va],probability(bundle,X.iloc[va]),t),
            'test_default_threshold':metrics(y.iloc[te],test_p,.5),
            'test_optimized_threshold':metrics(y.iloc[te],test_p,t),
            'test_uncalibrated':metrics(y.iloc[te],model.predict_proba(X.iloc[te])[:,1],.5),
            'calibration_coefficient':float(cal.coef_[0,0])}
        if name=='pre_pricing':
            joblib.dump(bundle,args.out/'credit_risk_bundle.joblib')
        print(name,json.dumps(report['models'][name],indent=2),flush=True)
    lr=Pipeline([('preprocessor',preprocess(NUM,CAT,True)),('classifier',LogisticRegression(max_iter=1000,class_weight='balanced',random_state=SEED))])
    lr.fit(df.iloc[tr][BASE],y.iloc[tr])
    report['logistic_baseline_test']=metrics(y.iloc[te],lr.predict_proba(df.iloc[te][BASE])[:,1],.5)
    pd.DataFrame({'row':df.index,'group':groups.astype(str),'partition':np.select([folds>=4,folds==2,folds==3],['train','calibration','threshold'],default='test')}).to_csv(args.out/'split_manifest.csv',index=False)
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2))
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
