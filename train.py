
"""Train a reproducible Random Forest insurance claim prediction model."""

from pathlib import Path
import json
import warnings

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from insurance.schema import FEATURES


# Project paths
ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
ART.mkdir(exist_ok=True)

# Dataset URL
DATA_URL = (
    "https://huggingface.co/datasets/mabilton/fremtpl2/"
    "resolve/main/freMTPL2freq.csv"
)

# Feature definitions
NUMERIC = [
    "Exposure",
    "VehPower",
    "VehAge",
    "DrivAge",
    "BonusMalus",
    "Density",
]

CATEGORICAL = [
    "Area",
    "VehBrand",
    "VehGas",
    "Region",
]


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

    required_columns = FEATURES + ["ClaimNb", "Exposure"]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise RuntimeError(
            f"Dataset is missing required columns: {missing_columns}"
        )

    # -------------------------------------------------
    # 3. Clean dataset
    # -------------------------------------------------

    df = df.loc[
        df["Exposure"].notna() & (df["Exposure"] > 0)
    ].copy()

    df["ClaimNb"] = pd.to_numeric(
        df["ClaimNb"], errors="coerce"
    ).fillna(0)

    if len(df) > 30000:
        df = df.sample(
            n=30000,
            random_state=42
        )

    print(f"Rows selected for training: {len(df):,}")

    # -------------------------------------------------
    # 4. Prepare features and target
    # -------------------------------------------------

    X = df[FEATURES].copy()

    y = (
        df["ClaimNb"] > 0
    ).astype(int)

    if y.nunique() < 2:
        raise RuntimeError(
            "Dataset must contain both claim and non-claim records."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print(
        f"Training records: {len(X_train):,}"
    )

    print(
        f"Testing records: {len(X_test):,}"
    )

    # -------------------------------------------------
    # 5. Preprocessing pipeline
    # -------------------------------------------------

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        ),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore")
        ),
    ])

    preprocessor = ColumnTransformer([
        (
            "num",
            numeric_pipeline,
            NUMERIC,
        ),
        (
            "cat",
            categorical_pipeline,
            CATEGORICAL,
        ),
    ])

    # -------------------------------------------------
    # 6. Random Forest model
    # -------------------------------------------------

    model = Pipeline([
        (
            "preprocess",
            preprocessor,
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=120,
                max_depth=16,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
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

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    metrics = {
        "selected_model": "Random Forest",
        "threshold": 0.5,

        "test_claim_rate": float(
            y_test.mean()
        ),

        "majority_baseline_accuracy": float(
            max(y_test.mean(), 1 - y_test.mean())
        ),

        "split": {
            "train": int(len(X_train)),
            "test": int(len(X_test)),
        },

        "models": {
            "Random Forest": {
                "test": {
                    "accuracy": float(
                        accuracy_score(y_test, predictions)
                    ),

                    "precision": float(
                        precision_score(
                            y_test,
                            predictions,
                            zero_division=0,
                        )
                    ),

                    "recall": float(
                        recall_score(
                            y_test,
                            predictions,
                            zero_division=0,
                        )
                    ),

                    "f1": float(
                        f1_score(
                            y_test,
                            predictions,
                            zero_division=0,
                        )
                    ),

                    "roc_auc": float(
                        roc_auc_score(
                            y_test,
                            probabilities,
                        )
                    ),

                    "average_precision": float(
                        average_precision_score(
                            y_test,
                            probabilities,
                        )
                    ),
                }
            }
        },
    }

    # -------------------------------------------------
    # 9. Save trained model
    # -------------------------------------------------

    model_path = ART / "claim_model.joblib"

    joblib.dump(
        model,
        model_path,
        compress=3,
    )

    # -------------------------------------------------
    # 10. Save evaluation metrics
    # -------------------------------------------------

    metrics_path = ART / "metrics.json"

    metrics_path.write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    # -------------------------------------------------
    # 11. Display results
    # -------------------------------------------------

    print("-----------------------------------")
    print("CLAIMLENS MODEL TRAINING COMPLETE")
    print("-----------------------------------")

    print(f"Model saved: {model_path}")
    print(f"Metrics saved: {metrics_path}")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":

    warnings.filterwarnings(
        "ignore",
        category=UserWarning,
    )

    main()
