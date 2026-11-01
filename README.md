# Credit Risk Assessment
 
Predicts the probability that a loan applicant will default, using a calibrated XGBoost model served through FastAPI with a simple web interface.
 
**Live demo:** https://credit-risk-assessment-hqid.onrender.com/

## Dataset
 
32,581 loan records with 11 features covering the applicant, the loan and their credit history, plus a target showing whether the loan defaulted. About 22% of loans are defaults.
 
## Data processing
 
1. **Exploratory analysis** – Checked missing values (found in employment length and interest rate), the balance between default and non-default loans, outliers, and correlations between features.
2. **Cleaning** – Removed duplicate rows, kept only ages between 18 and 100, dropped records where employment length was greater than age, and dropped records with invalid or missing interest rates. 28,495 records remained.
3. **Train-test split** – Split the data 80/20, keeping the same default rate in both sets.
4. **Preprocessing** – Filled missing numeric values with the median and missing categories with a "Missing" label, then one-hot encoded the categorical features. Numeric features were scaled for Logistic Regression only. All steps were built into a pipeline so test data never leaks into training.
## Model
 
1. **Handling class imbalance** – Gave more weight to the smaller default class in both models.
2. **Cross-validation** – Compared Logistic Regression and XGBoost with 5-fold stratified cross-validation.
3. **Baseline model** – Trained Logistic Regression as a starting point.
4. **XGBoost and tuning** – Trained XGBoost and tuned its hyperparameters with randomized search.
5. **Threshold selection** – Chose a decision threshold of 0.764 instead of the default 0.5, picking the value with the best balance of precision and recall.
6. **Probability calibration** – Calibrated the model so its predicted probabilities match real default rates.
7. **Explainability** – Used SHAP to show which features matter most overall and why the model scored an individual applicant the way it did.
8. **Error analysis** – Reviewed false positives (safe applicants marked risky) and false negatives (risky applicants marked safe).
9. **Saving the model** – Saved the final model and threshold for the FastAPI app to load.
## Results (test set)
 
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| Logistic Regression | 81.8% | 55.7% | 77.9% | 0.649 | 0.873 |
| XGBoost | 92.8% | 86.1% | 79.9% | 0.829 | 0.951 |
| XGBoost (tuned) | 92.5% | 83.9% | 80.7% | 0.823 | 0.953 |
| XGBoost + threshold 0.764 | **93.9%** | **94.8%** | 75.9% | **0.843** | 0.951 |

## Getting Started

### Prerequisites

- Python 3.10, 3.11, or 3.12 installed on your machine.
- `pip` package manager.

### Installation

1. **Clone or navigate into the project directory**:
   ```bash
   git clone https://github.com/<your-username>/credit-risk-assessment.git
   cd "Credit Risk Assessment"
   ```

2. **Create and activate a virtual environment**:
   - **Windows**:
     ```powershell
     python -m venv .venv
     .venv\Scripts\activate
     ```
   - **macOS / Linux**:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### Running the Application

Start the FastAPI application using `uvicorn`:

```bash
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Once running:
- **Interactive Underwriting Dashboard**: Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.
- **Swagger / OpenAPI Documentation**: Open [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).
- **ReDoc Alternative API Docs**: Open [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc).

---

## Tech stack

Python · scikit-learn · XGBoost · SHAP · FastAPI
