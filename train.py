"""Train a reproducible Random Forest pipeline from OpenML freMTPL2freq (data id 41214)."""
from pathlib import Path
import json
import time
import warnings
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
from sklearn.datasets import fetch_openml
from insurance.schema import FEATURES

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)
NUMERIC = ["Exposure", "VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]
CATEGORICAL = ["Area", "VehBrand", "VehGas", "Region"]

def main():
    print("Downloading OpenML freMTPL2freq dataset (data_id=41214)...")

    dataset = None

    for attempt in range(1, 4):
        try:
            dataset = fetch_openml(
                data_id=41214,
                as_frame=True,
                parser="auto"
            )
            break
        except Exception as exc:
            print(f"Download attempt {attempt} failed: {exc}")
            if attempt == 3:
                raise RuntimeError(
                    "Could not download the OpenML dataset after 3 attempts."
                ) from exc
            time.sleep(15)

    df = dataset.frame.copy()

    if "ClaimNb" not in df.columns and getattr(dataset, "target", None) is not None:
        df["ClaimNb"] = dataset.target

    if "ClaimNb" not in df.columns:
        raise RuntimeError("OpenML dataset did not contain ClaimNb.")
    df = df.loc[df["Exposure"].notna() & (df["Exposure"] > 0)].copy()
    if len(df) > 30000:
        df = df.sample(n=30000, random_state=42)
    X = df[FEATURES].copy()
    y = (pd.to_numeric(df["ClaimNb"], errors="coerce").fillna(0) > 0).astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL)
    ])
    model = Pipeline([("preprocess", pre), ("classifier", RandomForestClassifier(
        n_estimators=120, max_depth=16, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=42
    ))])
    print(f"Training on {len(X_train):,} rows; holding out {len(X_test):,} rows...")
    model.fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    metrics = {
        "selected_model": "Random Forest", "threshold": 0.5,
        "test_claim_rate": float(y_test.mean()), "majority_baseline_accuracy": float(max(y_test.mean(), 1-y_test.mean())),
        "split": {"train": int(len(X_train)), "test": int(len(X_test))},
        "models": {"Random Forest": {"test": {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, prob)),
            "average_precision": float(average_precision_score(y_test, prob))
        }}}
    }
    joblib.dump(model, ART / "claim_model.joblib", compress=3)
    (ART / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("Saved artifacts/claim_model.joblib and artifacts/metrics.json")
    print(json.dumps(metrics, indent=2))

if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
