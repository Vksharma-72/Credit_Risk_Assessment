# Credit Risk Assessment — Credit Ledger

An end-to-end consumer loan underwriting service that predicts the probability of loan default from an applicant's credit and loan profile. It exposes a FastAPI prediction API, a calibrated XGBoost model serialized with `joblib`, and a browser-facing underwriting desk ("Credit Ledger") that renders risk verdicts with a probability gauge and an adjustable decision threshold.

**Dataset source:** [Kaggle — Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset?select=credit_risk_dataset.csv)

[![Python](https://img.shields.io/badge/python-3.11-blue)](.python-version)
[![FastAPI](https://img.shields.io/badge/fastapi-latest-green)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/xgboost-latest-green)](https://xgboost.readthedocs.io/)

---

## Table of contents

- [What this project does](#what-this-project-does)
- [Dataset](#dataset)
- [Project structure](#project-structure)
- [Model analysis — `credit_risk_model.pkl`](#model-analysis--credit_risk_modelpkl)
- [Input features & schema](#input-features--schema)
- [API reference](#api-reference)
- [Frontend — Credit Ledger desk](#frontend--credit-ledger-desk)
- [Installation & running locally](#installation--running-locally)
- [How predictions & thresholding work](#how-predictions--thresholding-work)
- [Example usage](#example-usage)
- [Limitations & disclaimer](#limitations--disclaimer)

---

## What this project does

Given a loan application (applicant demographics, income, employment, loan amount/intent/grade/rate, and credit-bureau fields), the service:

1. Preprocesses the raw inputs (median imputation for numerics, constant imputation + one-hot encoding for categoricals).
2. Runs them through a calibrated XGBoost classifier (`credit_risk_model.pkl`).
3. Returns a **default probability** (0–1), a binary **default prediction** (0 = Low Risk, 1 = High Risk), and the **decision threshold** used.
4. Provides runtime endpoints to read and update the decision threshold without restarting the service.
5. Serves a single-page underwriting UI (`static/`) that lets a desk officer key in an application and see an instant risk verdict with an animated gauge.

This is a **reference/educational underwriting demo**, not a production credit decisioning system.

---

## Dataset

The model was trained on the Kaggle [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset?select=credit_risk_dataset.csv), shipped in `data/credit_risk_dataset.csv`.

| Property | Value |
|---|---|
| Rows | 32,581 |
| Columns | 12 |
| Target | `loan_status` (0 = repaid / no default, 1 = default) |
| Class balance | ~78.2% no default, ~21.8% default (imbalanced) |
| Missing values | `person_emp_length` (895), `loan_int_rate` (3,116) |

**Features**

| Feature | Type | Description |
|---|---|---|
| `person_age` | numeric | Applicant age in years |
| `person_income` | numeric | Annual income |
| `person_home_ownership` | categorical | `RENT`, `MORTGAGE`, `OWN`, `OTHER` |
| `person_emp_length` | numeric | Employment length in years |
| `loan_intent` | categorical | `PERSONAL`, `EDUCATION`, `MEDICAL`, `VENTURE`, `HOMEIMPROVEMENT`, `DEBTCONSOLIDATION` |
| `loan_grade` | categorical | Loan grade `A`–`G` |
| `loan_amnt` | numeric | Loan amount requested |
| `loan_int_rate` | numeric | Interest rate (%) |
| `loan_percent_income` | numeric | Loan amount as a fraction of income |
| `cb_person_default_on_file` | categorical | Prior default on file: `Y` / `N` |
| `cb_person_cred_hist_length` | numeric | Credit history length in years |

---

## Project structure

```
Credit-Risk-Assesment/
├── README.md                      # this file
├── main.py                        # FastAPI app + prediction + threshold endpoints
├── credit_risk_model.pkl          # trained calibrated XGBoost model (joblib)
├── best_threshold.pkl             # serialized decision threshold (float, default 0.5)
├── data/
│   └── credit_risk_dataset.csv    # training dataset (Kaggle)
├── static/
│   ├── index.html                 # Credit Ledger underwriting UI
│   ├── script.js                  # frontend logic (fetch /predict, gauge, stamp)
│   └── style.css                  # UI styles (dark "ledger" theme)
├── Credit_Risk.ipynb              # model training / exploration notebook
├── requirements.txt               # Python dependencies
├── pyproject.toml                 # project metadata (requires-python >=3.11)
├── render.yaml
├── runtime.txt                    # python-3.11.9
├── .python-version                # 3.11
└── .gitignore                     # Python / venv ignores
```

---

## Model analysis — `credit_risk_model.pkl`

The artifact was inspected with `joblib.load()` and is a **scikit-learn `CalibratedClassifierCV`** wrapping an XGBoost pipeline.

### Architecture

```
CalibratedClassifierCV
├── cv = 5 (5-fold calibration)
├── method = 'sigmoid' (Platt scaling per fold)
└── estimator = Pipeline
    ├── preprocessor = ColumnTransformer
    │   ├── num pipeline: SimpleImputer(strategy='median')
    │   │     → person_age, person_income, person_emp_length, loan_amnt,
    │   │        loan_int_rate, loan_percent_income, cb_person_cred_hist_length
    │   └── cat pipeline: SimpleImputer(strategy='constant', fill_value='Missing')
    │         + OneHotEncoder(handle_unknown='ignore')
    │         → person_home_ownership, loan_intent, loan_grade, cb_person_default_on_file
    └── classifier = XGBClassifier(objective='binary:logistic')
        ├── n_estimators = 400
        ├── max_depth = 7
        └── learning_rate ≈ 0.091
```

### Key properties

| Property | Value |
|---|---|
| Serialized with | `joblib` |
| File size | ~6.8 MB |
| Model type | `sklearn.calibration.CalibratedClassifierCV` |
| Inner estimator | `Pipeline` → `ColumnTransformer` → `XGBClassifier` |
| `classes_` | `[0, 1]` (0 = no default, 1 = default) |
| `n_features_in_` (model input) | 11 raw features |
| `n_features_in_` (XGB after encoding) | 26 one-hot-expanded features |
| Calibrated classifiers | 5 (one per CV fold) |
| Probability output | `predict_proba` returns P(class = 1) |

### Why calibration matters

The raw XGBoost score is passed through sigmoid calibration fitted on held-out CV folds, so `predict_proba` outputs are better aligned with observed default frequencies — important when the number is shown to users as a "default probability" and compared against a threshold.

### `best_threshold.pkl`

A single Python `float`, value **`0.5`** (21 bytes). The API treats values `> 1.0` as percentages (e.g. `50` → `0.5`) and auto-corrects unreasonable thresholds (≥ 0.99) back to `0.5`.

---

## Input features & schema

The API request body (`POST /predict`) is validated with Pydantic (`LoanApplication`):

| Field | Type | Required | Notes |
|---|---|---|---|
| `person_age` | int | ✅ | e.g. 30 |
| `person_income` | float | ✅ | annual income |
| `person_home_ownership` | str | ✅ | `RENT` \| `MORTGAGE` \| `OWN` \| `OTHER` |
| `person_emp_length` | float | ✅ | years employed |
| `loan_intent` | str | ✅ | loan purpose |
| `loan_grade` | str | ✅ | `A`–`G` |
| `loan_amnt` | float | ✅ | loan amount |
| `loan_int_rate` | float | ✅ | interest rate (%) |
| `loan_percent_income` | float | ✅ | loan amount ÷ income (0–1) |
| `cb_person_default_on_file` | str | ✅ | `Y` \| `N` |
| `cb_person_cred_hist_length` | int | ✅ | credit history years |

Categorical values unknown at training time are handled gracefully by the one-hot encoder (`handle_unknown='ignore'`); missing numerics are imputed with the training median.

---

## API reference

Base URL: `http://localhost:8000` (or your deployed server). Interactive docs at `/docs`, OpenAPI schema at `/openapi.json`.

### `POST /predict`
Assess a loan application.

**Request** — JSON matching `LoanApplication`.

**Response**
```json
{
  "default_probability": 0.3421,
  "default_prediction": 0,
  "threshold": 0.5,
  "Result": "Low Risk"
}
```

- `default_probability` — P(default) from `model.predict_proba`, resolved robustly via `classes_` (so it works whether class 1 is column 0 or 1).
- `default_prediction` — `1` if `probability >= threshold`, else `0`.
- `Result` — `"High Risk"` or `"Low Risk"`.
- `threshold` — decision threshold in effect (fraction 0–1).

### `GET /threshold`
Read the current decision threshold.
```json
{ "threshold": 0.5, "threshold_percent": 50.0 }
```

### `POST /threshold`
Update the decision threshold at runtime (no restart). Body: `{ "threshold": 0.6 }`. Accepts a fraction between 0 and 1.

### `GET /` (static)
Serves the Credit Ledger underwriting UI from `static/`.

---

## Frontend — Credit Ledger desk

The `static/` folder is a self-contained single-page app mounted at `/`:

- **Three-section application form:** Applicant (age, income, home ownership, employment length), Loan request (intent, grade, amount, rate, loan-to-income), Credit bureau file (prior default, credit history length).
- **Live ratio calculator:** loan-as-% of income auto-recomputes from income and amount.
- **API status indicator:** polls `/openapi.json` and shows a green/red dot.
- **Verdict panel:** animated circular gauge showing default probability, a threshold tick mark, a "LOW RISK"/"HIGH RISK" stamp animation, and a ledger-facts summary.
- **Dark ledger theme** with Source Serif 4 / IBM Plex Sans / IBM Plex Mono typography.

---

## Installation & running locally

### Prerequisites
Python 3.11+ (see `.python-version` / `runtime.txt`).

### 1. Clone & create a virtual environment
```bash
git clone <this-repo>
cd Credit-Risk-Assesment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the server
```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000` for the desk UI, or `http://localhost:8000/docs` for the API docs.

### Example `curl` request
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "person_age": 30,
    "person_income": 600000,
    "person_home_ownership": "RENT",
    "person_emp_length": 5,
    "loan_intent": "PERSONAL",
    "loan_grade": "C",
    "loan_amnt": 100000,
    "loan_int_rate": 11.5,
    "loan_percent_income": 0.17,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 6
  }'
```

### Example Python client
```python
import requests

payload = { ... }  # see schema above
r = requests.post("http://localhost:8000/predict", json=payload)
print(r.json())
# {'default_probability': 0.21, 'default_prediction': 0, 'threshold': 0.5, 'Result': 'Low Risk'}
```

---

## How predictions & thresholding work

1. `lifespan` loads `credit_risk_model.pkl` and `best_threshold.pkl` into memory at startup and clears them on shutdown.
2. On `POST /predict`, the payload is converted to a single-row `DataFrame` with the 11 training features in the same column order.
3. `model.predict_proba(input_df)[0]` returns class probabilities; the code reads `model.classes_` to locate class `1` (default) instead of hardcoding column index 1, so it is robust to class ordering.
4. The threshold is normalized: values `> 1.0` are interpreted as percentages (÷ 100); values `≥ 0.99` are auto-corrected to `0.5`; the result is clamped to `[0, 1]`.
5. Prediction = `1` (High Risk) if `probability >= threshold`, else `0` (Low Risk).

---

## Limitations & disclaimer

- Trained on a single public Kaggle dataset; performance has not been validated on external or out-of-time populations.
- The dataset is class-imbalanced (~22% defaults) and contains missing values that are median/constant imputed — results depend on that preprocessing.
- Categorical encoders use `handle_unknown='ignore'`, so unseen categories produce all-zero one-hot rows rather than errors.
- This is a **reference/educational demo**. Outputs are model estimates, not a lending decision, and should not be used for actual credit underwriting without regulatory review, bias/fairness testing, recalibration, and production governance.
- Records are "for reference only" per the UI footer.

---

### Dataset source
https://www.kaggle.com/datasets/laotse/credit-risk-dataset?select=credit_risk_dataset.csv
