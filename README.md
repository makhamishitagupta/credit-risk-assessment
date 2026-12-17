# Explainable Credit Risk Assessment

An end-to-end machine learning application that estimates loan default risk and explains individual predictions using XGBoost and SHAP. The model combines structured preprocessing, class imbalance handling, calibrated probabilities, and validation-based threshold selection with an interactive web dashboard.

**Live demo:** [Credit Risk Assessment](https://credit-risk-assessment-hqid.onrender.com/) — verify that the deployment is running the revised model and API described below.

## Features

- Loan default probability prediction using XGBoost
- Missing-value handling, categorical encoding and class imbalance weighting
- Stratified group cross-validation and randomized hyperparameter search
- Sigmoid probability calibration and F1-based threshold selection on separate validation data
- Individual feature contributions using SHAP, expressed in calibrated log-odds
- FastAPI REST service with input validation and an interactive HTML/CSS/JavaScript dashboard
- Reproducible training, evaluation artifacts and automated tests

## Tech Stack

| Component | Technologies |
| --- | --- |
| Machine learning | Python, XGBoost, scikit-learn |
| Data processing | pandas, NumPy, SciPy |
| Explainable AI | SHAP |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Model persistence | Joblib |
| Hosting | Render |

## Architecture

```mermaid
flowchart LR
    CSV[Loan dataset] --> Clean[Data cleaning and grouping]
    Clean --> Train[Training and cross-validation]
    Train --> XGB[XGBoost]
    Clean --> Cal[Calibration partition]
    XGB --> Sigmoid[Sigmoid calibration]
    Cal --> Sigmoid
    Clean --> Val[Threshold validation]
    Sigmoid --> Threshold[Select F1 threshold]
    Val --> Threshold
    Threshold --> Artifact[Versioned model bundle]
    Clean --> Test[Held-out test partition]
    Artifact --> Eval[Final evaluation]
    Test --> Eval
    UI[Web dashboard] --> API[FastAPI]
    Artifact --> API
    API --> Result[Default probability and risk class]
    API --> SHAP[Calibrated SHAP explanations]
    Result --> UI
    SHAP --> UI
```

## Dataset

The original dataset contains **32,581 loan records**. After removing exact duplicates and invalid records, 32,409 records remain. Missing numeric values are imputed within the training pipeline.

The primary model uses nine predictors, including the derived loan-to-income ratio:

- Applicant age, annual income, home ownership and employment length
- Loan purpose, requested amount and loan-to-income ratio
- Historical default indicator and credit history length

The binary target is `loan_status` (1 = default, 0 = non-default).

Loan grade and interest rate are excluded from the primary pre-pricing model because they may be determined during underwriting. A separate sensitivity model includes those variables to assess their predictive contribution, conditional on their availability at prediction time.

## Training and Evaluation

Identical pre-pricing predictor vectors are grouped to prevent overlap across partitions. All fitted preprocessing is restricted to the appropriate training rows.

| Partition | Records | Purpose |
| --- | ---: | --- |
| Training | 19,445 | Model fitting and stratified group cross-validation |
| Calibration | 3,241 | Fit sigmoid probability calibration |
| Threshold validation | 3,241 | Select the threshold maximizing F1-score |
| Held-out test | 6,482 | Evaluate the frozen model and threshold |

Training uses class imbalance weighting, three-fold stratified group cross-validation and deterministic randomized hyperparameter sampling optimized for average precision. Calibration is learned independently of the model training partition. The decision threshold is chosen independently of the test partition.

### Internal test-set results

| Metric | Pre-pricing model (primary) | Known-loan-terms model (comparison) |
| --- | ---: | ---: |
| Accuracy | 88.57% | 93.47% |
| Precision | 80.36% | 97.07% |
| Recall | 63.19% | 72.36% |
| F1-score | 0.7075 | 0.8291 |
| ROC-AUC | **0.9005** | 0.9451 |
| Average precision | 0.8125 | 0.8990 |
| Brier score | 0.0843 | 0.0547 |
| Decision threshold | 0.373852 | 0.559342 |

The primary model's Brier score decreased from 0.0975 to 0.0843 after calibration. Its precision–recall trade-off reflects the F1-maximizing threshold chosen on validation data, not a real-world lending cost function.

The known-loan-terms model is a comparison experiment, not the model served by the revised API. Results are from an internal holdout of the previously explored dataset, not an independent external or temporal validation set.

## Explainable AI

SHAP TreeExplainer computes contributions to the XGBoost raw prediction margin. These contributions are transformed using the fitted sigmoid calibration coefficients and grouped by original feature to explain the calibrated prediction in log-odds.

Positive contributions increase the model's estimated default risk; negative contributions decrease it. Applying the sigmoid function to the explanation baseline plus the contributions reconstructs the calibrated probability. This relationship is checked by automated tests.

SHAP describes model associations, not causal effects or definitive reasons for a lending decision.

## Getting Started

Prerequisite: Python 3.12.

```bash
git clone https://github.com/makhamishitagupta/credit-risk-assessment.git
cd credit-risk-assessment
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install dependencies, train the model and run tests:

```bash
python -m pip install -r requirements.txt
python train.py
python -m unittest -v test_api test_training
```

Start the FastAPI server:

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

- Dashboard: http://127.0.0.1:8000/
- Swagger API documentation: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

Only load trusted model artifacts generated by this project's training script.

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | / | Interactive web dashboard |
| GET | /health | Model readiness and version |
| POST | /predict | Calibrated risk probability, classification and SHAP explanation |

Example request to `POST /predict`:

```json
{
  "person_age": 30,
  "person_income": 60000,
  "person_home_ownership": "RENT",
  "person_emp_length": 5,
  "loan_intent": "PERSONAL",
  "loan_amnt": 10000,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 6
}
```

The API calculates loan-to-income ratio on the server and returns the calibrated default probability, binary risk classification, selected threshold, model version, SHAP contributions and warnings. Amounts must be expressed in the dataset's original units.

