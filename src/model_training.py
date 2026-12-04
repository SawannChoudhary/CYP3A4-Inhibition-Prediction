
"""
CYP3A4 Inhibition Prediction: Baseline Model Training

This script:
1. Loads the RDKit molecular feature matrix.
2. Loads the previously generated random data split.
3. Trains five baseline classifiers.
4. Evaluates models on validation data.
5. Records training and prediction times.
6. Saves trained models and validation predictions.

The independent test set is not used in this experiment.
"""

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    confusion_matrix
)

from xgboost import XGBClassifier


# --------------------------------------------------
# 1. Project paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FEATURE_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "molecular_features.csv"
)

SPLIT_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "splits" / "random_split.csv"
)

MODEL_DIR = PROJECT_ROOT / "models"
RESULT_DIR = (
    PROJECT_ROOT / "results"
    / "model_comparison"
    / "random_validation"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# --------------------------------------------------
# 2. Define feature columns
# --------------------------------------------------

DESCRIPTOR_COLUMNS = [
    "molecular_weight",
    "logP",
    "TPSA",
    "HBD",
    "HBA",
    "rotatable_bonds",
    "aromatic_rings"
]


# --------------------------------------------------
# 3. Load molecular features and split assignments
# --------------------------------------------------

print("\nLoading molecular feature matrix...")

if not FEATURE_PATH.exists():
    raise FileNotFoundError(FEATURE_PATH)

if not SPLIT_PATH.exists():
    raise FileNotFoundError(SPLIT_PATH)

features = pd.read_csv(FEATURE_PATH)
splits = pd.read_csv(SPLIT_PATH)

fingerprint_columns = sorted(
    [
        column for column in features.columns
        if column.startswith("morgan_")
    ]
)

if len(fingerprint_columns) != 2048:
    raise ValueError(
        f"Expected 2048 fingerprint columns, "
        f"found {len(fingerprint_columns)}."
    )

feature_columns = (
    DESCRIPTOR_COLUMNS + fingerprint_columns
)

required_feature_columns = (
    ["source_index", "Y"] + feature_columns
)

missing_columns = set(required_feature_columns) - set(features.columns)

if missing_columns:
    raise ValueError(
        f"Missing feature columns: {missing_columns}"
    )

# Merge split assignments using the original row identifier.
data = features.merge(
    splits[["source_index", "split", "Y"]],
    on="source_index",
    how="left",
    suffixes=("", "_split"),
    validate="one_to_one"
)

if data["split"].isna().any():
    raise ValueError("Some records have no split assignment.")

if not (data["Y"] == data["Y_split"]).all():
    raise ValueError("Target labels differ between feature and split files.")

data = data.drop(columns=["Y_split"])

if data[feature_columns].isnull().any().any():
    raise ValueError("Missing values found in molecular features.")

if not np.isfinite(
    data[feature_columns].to_numpy(dtype=np.float64)
).all():
    raise ValueError("Non-finite molecular feature values detected.")

print("Feature matrix:", data.shape)
print("Number of molecular features:", len(feature_columns))
print("Number of fingerprint features:", len(fingerprint_columns))


# --------------------------------------------------
# 4. Select training and validation records
# --------------------------------------------------

train_data = data[data["split"] == "train"].copy()
validation_data = data[data["split"] == "validation"].copy()

X_train = train_data[feature_columns]
y_train = train_data["Y"].astype(int)

X_validation = validation_data[feature_columns]
y_validation = validation_data["Y"].astype(int)

print("\nTraining compounds:", len(X_train))
print("Validation compounds:", len(X_validation))

print("\nTraining label distribution:")
print(y_train.value_counts())

print("\nValidation label distribution:")
print(y_validation.value_counts())


# --------------------------------------------------
# 5. Define descriptor preprocessing
# --------------------------------------------------

# Scale continuous descriptors for linear models.
# Keep binary Morgan fingerprint bits unchanged.

linear_preprocessor = ColumnTransformer(
    transformers=[
        (
            "descriptors",
            StandardScaler(),
            DESCRIPTOR_COLUMNS
        ),
        (
            "fingerprints",
            "passthrough",
            fingerprint_columns
        )
    ],
    remainder="drop"
)


# --------------------------------------------------
# 6. Define baseline classifiers
# --------------------------------------------------

models = {

    "Dummy_Classifier": DummyClassifier(
        strategy="most_frequent"
    ),

    "Logistic_Regression": Pipeline([
        (
            "preprocessor",
            linear_preprocessor
        ),
        (
            "classifier",
            LogisticRegression(
                C=1.0,
                max_iter=3000,
                random_state=RANDOM_STATE
            )
        )
    ]),

    "Random_Forest": RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "Linear_SVM": Pipeline([
        (
            "preprocessor",
            linear_preprocessor
        ),
        (
            "classifier",
            LinearSVC(
                C=1.0,
                max_iter=10000,
                random_state=RANDOM_STATE,
                dual="auto"
            )
        )
    ]),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}


# --------------------------------------------------
# 7. Define evaluation function
# --------------------------------------------------

def evaluate_model(model, X, y_true):

    y_pred = model.predict(X)

    # Probability estimates where available.
    # Linear SVM uses decision scores instead.
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X)[:, 1]
    else:
        y_score = model.decision_function(X)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "specificity": specificity,
        "f1_score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, y_score),
        "average_precision": average_precision_score(
            y_true, y_score
        ),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp
    }

    return metrics, y_pred, y_score


# --------------------------------------------------
# 8. Train and evaluate baseline models
# --------------------------------------------------

results = []
prediction_records = []

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print("Training:", model_name)
    print("=" * 60)

    start_time = perf_counter()

    model.fit(X_train, y_train)

    training_time = perf_counter() - start_time

    prediction_start = perf_counter()

    metrics, predictions, scores = evaluate_model(
        model,
        X_validation,
        y_validation
    )

    prediction_time = perf_counter() - prediction_start

    metrics["model"] = model_name
    metrics["training_time_seconds"] = training_time
    metrics["prediction_time_seconds"] = prediction_time

    results.append(metrics)

    # Save validation predictions for later analysis.
    prediction_records.append(
        pd.DataFrame({
            "source_index": validation_data["source_index"].values,
            "model": model_name,
            "y_true": y_validation.values,
            "y_pred": predictions,
            "positive_class_score": scores
        })
    )

    # Save trained model locally.
    model_path = MODEL_DIR / f"{model_name}.joblib"

    joblib.dump(model, model_path)

    print(f"Training time: {training_time:.2f} seconds")
    print(f"Validation accuracy: {metrics['accuracy']:.4f}")
    print(f"Validation F1: {metrics['f1_score']:.4f}")
    print(f"Validation ROC-AUC: {metrics['roc_auc']:.4f}")


# --------------------------------------------------
# 9. Save comparison results
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="roc_auc",
    ascending=False
)

results_df.to_csv(
    RESULT_DIR / "baseline_model_comparison.csv",
    index=False
)

predictions_df = pd.concat(
    prediction_records,
    ignore_index=True
)

predictions_df.to_csv(
    RESULT_DIR / "validation_predictions.csv",
    index=False
)


# --------------------------------------------------
# 10. Print final comparison
# --------------------------------------------------

print("\n" + "=" * 75)
print("BASELINE MODEL COMPARISON")
print("=" * 75)

print(
    results_df[
        [
            "model",
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "average_precision",
            "mcc",
            "training_time_seconds"
        ]
    ].round(4).to_string(index=False)
)

print("\nResults saved in:", RESULT_DIR)
print("\nBaseline training completed successfully.")
