from pathlib import Path
import json
import joblib
import pandas as pd
from .schema import FEATURES, validate_inputs

BASE = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE / "artifacts" / "claim_model.joblib"
METRICS_PATH = BASE / "artifacts" / "metrics.json"

def load_artifacts():
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        raise RuntimeError("Model artifacts are missing. Run python train.py before starting the app.")
    return joblib.load(MODEL_PATH), json.loads(METRICS_PATH.read_text(encoding="utf-8"))

def predict_one(data, model=None, metrics=None):
    clean = validate_inputs(data)
    if model is None or metrics is None: model, metrics = load_artifacts()
    frame = pd.DataFrame([clean], columns=FEATURES)
    probability = float(model.predict_proba(frame)[0][1])
    threshold = float(metrics.get("threshold", 0.5))
    predicted = int(probability >= threshold)
    band = "Low" if probability < 0.05 else ("Moderate" if probability < 0.15 else "High")
    return {"probability": probability, "prediction_class": predicted, "risk_band": band, "threshold": threshold, "inputs": clean}
