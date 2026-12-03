"""Train a reproducible Random Forest insurance claim prediction model for ClaimLens."""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

# Project paths
ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)

# Dataset URL
DATA_URL = (
    "https://huggingface.co/datasets/mabilton/fremtpl2/"
    "resolve/main/freMTPL2freq.csv"
)

# Standardized 10-feature schema (matches ClaimLens UI & batch CSV)
FEATURES = [
    "Exposure",
    "VehPower",
    "VehAge",
    "DrivAge",
    "BonusMalus",
    "Density",
    "Area",
    "VehBrand",
    "VehGas",
    "Region",
]

CATEGORICAL = ["Area", "VehBrand", "VehGas", "Region"]
NUMERIC = ["Exposure", "VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]


def serialize_tree(estimator):
    """Export a fitted decision tree into a compact JSON-serializable dictionary."""
    tree = estimator.tree_
    return {
        "feature": tree.feature.tolist(),
        "threshold": [round(float(t), 6) for t in tree.threshold],
        "children_left": tree.children_left.tolist(),
        "children_right": tree.children_right.tolist(),
        "value": [
            [round(float(v[0][0]), 6), round(float(v[0][1]), 6)]
            for v in tree.value
        ],
    }


def main():
    # -------------------------------------------------
    # 1. Download dataset
    # -------------------------------------------------
    print("Downloading insurance dataset...")
    df = pd.read_csv(DATA_URL)
    print(f"Dataset downloaded: {len(df):,} rows")

    # -------------------------------------------------
    # 2. Validate dataset
    # -------------------------------------------------
    required_columns = FEATURES + ["ClaimNb"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise RuntimeError(f"Dataset is missing required columns: {missing_columns}")

    # -------------------------------------------------
    # 3. Clean & sample dataset
    # -------------------------------------------------
    df["Exposure"] = pd.to_numeric(df["Exposure"], errors="coerce")
    df["ClaimNb"] = pd.to_numeric(df["ClaimNb"], errors="coerce").fillna(0)
    df = df.loc[df["Exposure"].notna() & (df["Exposure"] > 0)].copy()

    # Strip whitespace & clean quotes from categorical strings (e.g., "'B12'" -> "B12")
    for col in CATEGORICAL:
        df[col] = df[col].astype(str).str.strip().str.strip("'\"")

    if len(df) > 50000:
        df = df.sample(n=50000, random_state=42)

    print(f"Rows selected for training: {len(df):,}")

    # -------------------------------------------------
    # 4. Prepare features and target
    # -------------------------------------------------
    X = df[FEATURES].copy()
    y = (df["ClaimNb"] > 0).astype(int)

    if y.nunique() < 2:
        raise RuntimeError("Dataset must contain both claim and non-claim records.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training records: {len(X_train):,} | Testing records: {len(X_test):,}")

    # -------------------------------------------------
    # 5. Preprocessing pipeline (Categorical first, then Numeric)
    # -------------------------------------------------
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
        ),
    ])

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    preprocessor = ColumnTransformer([
        ("cat", categorical_pipeline, CATEGORICAL),
        ("num", numeric_pipeline, NUMERIC),
    ])

    # -------------------------------------------------
    # 6. Random Forest Classifier (calibrated probabilities)
    # -------------------------------------------------
    model = Pipeline([
        ("preprocess", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=40,
                max_depth=10,
                min_samples_leaf=30,
                n_jobs=-1,
                random_state=42,
            ),
        ),
    ])

    # -------------------------------------------------
    # 7. Train model
    # -------------------------------------------------
    print("Training Random Forest model...")
    model.fit(X_train, y_train)
    print("Model training completed.")

    # -------------------------------------------------
    # 8. Evaluate model
    # -------------------------------------------------
    probabilities = model.predict_proba(X_test)[:, 1]
    threshold = 0.18  # Matches High-Risk actuarial threshold
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "selected_model": "Random Forest",
        "threshold": threshold,
        "test_claim_rate": round(float(y_test.mean()), 4),
        "split": {"train": int(len(X_train)), "test": int(len(X_test))},
        "metrics": {
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "precision": round(float(precision_score(y_test, predictions, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, predictions, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, predictions, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
            "average_precision": round(float(average_precision_score(y_test, probabilities)), 4),
            "brier_score": round(float(brier_score_loss(y_test, probabilities)), 4),
        },
    }

    # -------------------------------------------------
    # 9. Save Joblib Pipeline & Browser-Ready JSON Model
    # -------------------------------------------------
    joblib_path = ART / "claim_model.joblib"
    joblib.dump(model, joblib_path, compress=3)

    fitted_cat_encoder = model.named_steps["preprocess"].named_transformers_["cat"].named_steps["encoder"]
    category_maps = {
        col: {str(val): int(idx) for idx, val in enumerate(cats)}
        for col, cats in zip(CATEGORICAL, fitted_cat_encoder.categories_)
    }

    rf_estimator = model.named_steps["classifier"]
    json_artifact = {
        "feature_order": CATEGORICAL + NUMERIC,
        "category_maps": category_maps,
        "trees": [serialize_tree(est) for est in rf_estimator.estimators_],
    }

    json_path_art = ART / "claimlens_rf_model.json"
    json_path_root = ROOT / "claimlens_rf_model.json"
    json_str = json.dumps(json_artifact, separators=(",", ":"))
    json_path_art.write_text(json_str, encoding="utf-8")
    json_path_root.write_text(json_str, encoding="utf-8")

    metrics_path = ART / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("-----------------------------------")
    print("CLAIMLENS MODEL TRAINING COMPLETE")
    print("-----------------------------------")
    print(f"Joblib saved: {joblib_path}")
    print(f"Browser JSON saved: {json_path_root}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
