from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib
from contextlib import  asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

ml_model = {"model":"credit_risk_model.pkl"}



@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_model['model'] = joblib.load('credit_risk_model.pkl')
    ml_model['threshold'] = joblib.load('best_threshold.pkl')

    yield

    ml_model.clear()

app = FastAPI(lifespan=lifespan)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# The only columns that user will see and provide inputs.
class LoanApplication(BaseModel): # Pydantic Model (Validation)
    person_age: int
    person_income: float
    person_home_ownership: str
    person_emp_length: float
    loan_intent: str
    loan_grade: str
    loan_amnt: float
    loan_int_rate: float
    loan_percent_income: float
    cb_person_default_on_file: str
    cb_person_cred_hist_length: int


class ThresholdUpdate(BaseModel):
    threshold: float



@app.post('/predict')
def predict(data: LoanApplication):
    input_df = pd.DataFrame([data.model_dump()])

    # Get probabilities for all classes from the model
    proba = ml_model['model'].predict_proba(input_df)[0]

    # Identify the probability of class 1 (default).
    # Models may store classes in different orders, so check classes_
    # instead of hardcoding column index 1 (which could be "no default").
    if hasattr(ml_model['model'], 'classes_'):
        classes = list(ml_model['model'].classes_)
        if 1 in classes:
            probability = float(proba[classes.index(1)])
        else:
            # Fallback: assume column 1 is the positive class
            probability = float(proba[1])
    else:
        probability = float(proba[1])

    # --- Threshold validation ---
    # best_threshold.pkl may store the threshold as a fraction (0.5) or as a
    # percentage (50). Detect and normalize so it's always a 0-1 fraction.
    threshold = float(ml_model['threshold'])
    if threshold > 1.0:
        # Looks like it was saved as a percentage (e.g. 50 instead of 0.5)
        threshold = threshold / 100.0
        print(f"[WARN] Threshold was > 1, treated as percentage and divided by 100 -> {threshold:.4f}")

    # Safety: if threshold is unreasonably high (>= 99%), nothing will ever be
    # High Risk. Auto-correct to 0.5 (50%) so the model actually works.
    if threshold >= 0.99:
        print(f"[WARN] Threshold {threshold:.4f} is too high (>=99%), auto-correcting to 0.50")
        threshold = 0.5

    # Clamp to valid probability range [0, 1]
    threshold = max(0.0, min(1.0, threshold))

    prediction = int(probability >= threshold)

    # Debug logging — check console output to verify values
    print(f"[DEBUG] probability={probability:.4f}, threshold={threshold:.4f}, prediction={prediction}")

    return {
        "default_probability": probability,
        "default_prediction": prediction,
        "threshold": threshold,
        "Result": "High Risk" if prediction == 1 else "Low Risk"
    }


@app.get("/threshold")
def get_threshold():
    """Read the current decision threshold."""
    return {
        "threshold": float(ml_model.get("threshold", 0.5)),
        "threshold_percent": round(float(ml_model.get("threshold", 0.5)) * 100, 2),
    }


@app.post("/threshold")
def set_threshold(data: ThresholdUpdate):
    """
    Update the decision threshold at runtime (no restart needed).
    Accepts a JSON body: {"threshold": 0.5} (a fraction between 0 and 1).
    """
    new_threshold = data.threshold

    if not 0.0 <= new_threshold <= 1.0:
        return {"error": "Threshold must be between 0 and 1"}, 400

    ml_model["threshold"] = float(new_threshold)

    return {
        "message": "Threshold updated",
        "threshold": float(ml_model["threshold"]),
        "threshold_percent": round(float(ml_model["threshold"]) * 100, 2),
    }


app.mount("/", StaticFiles(directory="static", html=True), name="static")
