# Explainable Credit Risk Assessment — proposed audit revision

Educational portfolio project only; not a lending decision or production-ready risk system. No GitHub changes or Render deployment have been performed.

## Run locally (Python 3.12)
```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\\Scripts\\activate
python -m pip install -r requirements.txt
python train.py
python -m unittest -v test_api test_training
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```
Visit http://127.0.0.1:8000/ or /docs. A trusted, locally generated pre-pricing model is included under artifacts/; do not load untrusted pickle/joblib files. Retrain with the pinned environment if necessary. Render start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`; supply the newly generated artifact at artifacts/credit_risk_bundle.joblib. Replace the prior notebook and remove old model/threshold pickle files only after reviewing the proposed revision. The API schema has changed: do not send loan_grade, loan_int_rate, or loan_percent_income. Ratio is derived server side.

## Dataset and split
Original Git blob SHA: 199f442a1f0e9d7498365b870725febac5a1f4e6. Dataset retained unchanged in this archive. 32,581 raw rows, 165 exact duplicates removed, 32,409 cleaned rows. Missing employment and interest values are preserved for imputation. Negative interest records would be excluded consistently from the shared comparison cohort. Ratios recalculated from amount/income. Ten stratified group folds with seed 671; identical pre-pricing predictor vectors grouped. Training 19,445; calibration 3,241; threshold 3,241; final holdout 6,482. Three-fold stratified group CV, six deterministic sampled hyperparameter configurations, average precision optimization; positive class weights recomputed on each training fold. Median numerical imputation, categorical most-frequent imputation and one-hot transformation fit inside each training fold.

## Results
A = pre-pricing (nine features including derived loan-to-income ratio); B = loan terms known (11 features). A is the predeclared deployment model. B is a sensitivity comparison only.
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision | Brier | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic baseline (A, 0.5) | 0.7430 | 0.4430 | 0.6798 | 0.5364 | 0.8051 | 0.6099 | 0.1721 | 0.5 |
| A calibrated (0.5) | 0.8906 | 0.9061 | 0.5578 | 0.6905 | 0.9005 | 0.8125 | 0.0843 | 0.5 |
| A calibrated (validation F1) | 0.8857 | 0.8036 | 0.6319 | 0.7075 | 0.9005 | 0.8125 | 0.0843 | 0.373852 |
| B calibrated (validation F1) | 0.9347 | 0.9707 | 0.7236 | 0.8291 | 0.9451 | 0.8990 | 0.0547 | 0.559342 |

See artifacts/metrics.json for complete metrics and confusion matrices, artifacts/split_manifest.csv for reproducible partitions, train.log and test.log for run evidence.

## Model and explainability
Fit XGBoost on training only, then fit a sigmoid (logistic regression on raw tree margins) using unweighted calibration rows. Select F1-optimal threshold on separate validation rows. Apply same frozen model/calibrator/threshold to test and API (>= consistently). Save pipeline, calibrator, threshold, feature list, model type and version together. Calibration is evaluated with Brier score and log loss. SHAP TreeExplainer explains raw tree margins; for sigmoid logit a*m+b the contributions are multiplied by a, the baseline is a*expected_margin+b, then a sigmoid of their sum reconstructs the calibrated probability. One-hot contributions are grouped into original fields. These are model associations, not causal reasons. Frontend renders contributions with textContent.

## Audit findings / limitations
- Original cell 60 optimized F1 on test labels and evaluated the same set; threshold was for untuned model yet cells 85–86 saved calibrated tuned model with that threshold. Fixed.
- Original cells 43/50 ignored misspelled learning_Rate. Cell 39 did not apply threshold argument. Cell 53 randomized search had no fixed seed. Fixed with deterministically sampled CV and shared evaluation/prediction.
- Original cells 22–23 silently discarded missing values due to comparison with NaN; corrected, so dataset sizes are not directly comparable.
- Original SHAP explained tuned uncalibrated model offline; API did not return explanations. Corrected in new API, with equality test for calibrated logit reconstruction.
- Original frontend displayed rupees without verified dataset currency; current amounts must use dataset units. API derives rather than trusts ratio and validates categories/ranges/age relationships.
- Loan grade/rate may originate from prior underwriting; excluded from A. B is not evidence that these features are leakage, nor is it appropriate before pricing. Past-default field provenance must also be confirmed. Training feature availability remains conditional on dataset documentation.
- Previously inspected dataset, no fresh external/temporal holdout, no borrower IDs or observation timestamps; grouped identical predictors cannot guarantee independent borrowers. Calibrated probabilities do not prove reliability in other populations. No protected-group fairness, regulatory, security, model drift, economic cost or production suitability validation. F1 used for research, not a real lending profit/cost function. Model A misses many defaulters; no claim of production readiness.
- Test suite exercises local ASGI API, validation, SHAP reconstruction, partitions, artifacts and static delivery. No live Render deployment or browser visual verification performed.
