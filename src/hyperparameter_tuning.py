
"""
CYP3A4 Inhibition Prediction
Random Forest Hyperparameter Optimization

Experimental design:
- Random Forest classifier
- 10 sampled hyperparameter combinations
- 5-fold stratified cross-validation
- ROC-AUC as the primary selection metric
- Independent validation evaluation

The independent test set is never accessed.
"""

from pathlib import Path
from time import perf_counter
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    ParameterSampler
)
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


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURE_PATH = (
    ROOT / "data" / "processed"
    / "molecular_features.csv"
)

SPLIT_PATH = (
    ROOT / "data" / "processed"
    / "splits" / "random_split.csv"
)

MODEL_DIR = ROOT / "models"

RESULT_DIR = (
    ROOT / "results"
    / "hyperparameter_tuning"
    / "Random_Forest"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_ITER = 10
CV_FOLDS = 5


# ==================================================
# 2. DEFINE FEATURE COLUMNS
# ==================================================

DESCRIPTOR_COLUMNS = [
    "molecular_weight",
    "logP",
    "TPSA",
    "HBD",
    "HBA",
    "rotatable_bonds",
    "aromatic_rings"
]


# ==================================================
# 3. LOAD DATA
# ==================================================

print("\nLoading molecular feature matrix...", flush=True)

features = pd.read_csv(FEATURE_PATH)
splits = pd.read_csv(SPLIT_PATH)

fingerprint_columns = sorted(
    column for column in features.columns
    if column.startswith("morgan_")
)

if len(fingerprint_columns) != 2048:
    raise ValueError("Expected 2048 Morgan fingerprint features.")

FEATURE_COLUMNS = (
    DESCRIPTOR_COLUMNS + fingerprint_columns
)

data = features.merge(
    splits[["source_index", "split", "Y"]],
    on="source_index",
    how="inner",
    suffixes=("", "_split"),
    validate="one_to_one"
)

if len(data) != len(features):
    raise ValueError("Feature and split records do not match.")

if not (data["Y"] == data["Y_split"]).all():
    raise ValueError("Target labels do not match.")

if data[FEATURE_COLUMNS].isnull().any().any():
    raise ValueError("Missing molecular features detected.")

data = data.drop(columns=["Y_split"])

if not np.isfinite(
    data[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
).all():
    raise ValueError("Non-finite feature values detected.")


# ==================================================
# 4. PREPARE TRAINING AND VALIDATION DATA
# ==================================================

train_data = data[data["split"] == "train"].copy()

validation_data = data[
    data["split"] == "validation"
].copy()

# Random Forest does not require feature scaling.
# Float32 reduces memory usage.

X_train = train_data[FEATURE_COLUMNS].astype(np.float32)
y_train = train_data["Y"].astype(int)

X_validation = validation_data[FEATURE_COLUMNS].astype(np.float32)
y_validation = validation_data["Y"].astype(int)

print("\nDataset information")
print("-------------------")
print("Training compounds:", len(X_train))
print("Validation compounds:", len(X_validation))
print("Number of features:", len(FEATURE_COLUMNS))

print("\nTraining class distribution:")
print(y_train.value_counts())


# ==================================================
# 5. CROSS-VALIDATION CONFIGURATION
# ==================================================

cv = StratifiedKFold(
    n_splits=CV_FOLDS,
    shuffle=True,
    random_state=RANDOM_STATE
)

# Store identical fold assignments for every candidate.
cv_splits = list(cv.split(X_train, y_train))

print("\nCross-validation folds:", CV_FOLDS)
print("Parameter combinations:", N_ITER)


# ==================================================
# 6. DEFINE HYPERPARAMETER SEARCH SPACE
# ==================================================

parameter_space = {

    "n_estimators": [100, 200, 300],

    "max_depth": [None, 20, 40],

    "min_samples_split": [2, 5, 10],

    "min_samples_leaf": [1, 2, 4],

    "max_features": ["sqrt", 0.2, 0.4],

    "class_weight": [None, "balanced_subsample"]
}

candidates = list(
    ParameterSampler(
        parameter_space,
        n_iter=N_ITER,
        random_state=RANDOM_STATE
    )
)


# ==================================================
# 7. EVALUATION FUNCTION
# ==================================================

def calculate_metrics(y_true, predictions, scores):
    """Calculate classification performance metrics."""

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),

        "precision": float(
            precision_score(
                y_true, predictions, zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true, predictions, zero_division=0
            )
        ),

        "specificity": float(specificity),

        "f1_score": float(
            f1_score(
                y_true, predictions, zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_true, scores)
        ),

        "average_precision": float(
            average_precision_score(y_true, scores)
        ),

        "mcc": float(
            matthews_corrcoef(y_true, predictions)
        )
    }


# ==================================================
# 8. RUN MANUAL SEQUENTIAL CROSS-VALIDATION
# ==================================================

candidate_results = []

total_candidates = len(candidates)

overall_start = perf_counter()

print("\n" + "=" * 70)
print("RANDOM FOREST HYPERPARAMETER OPTIMIZATION")
print("=" * 70, flush=True)

for candidate_number, parameters in enumerate(
    candidates,
    start=1
):

    candidate_start = perf_counter()

    print(
        f"\nCandidate {candidate_number}/{total_candidates}",
        flush=True
    )

    print("Parameters:", parameters, flush=True)

    fold_metrics = []

    # ----------------------------------------------
    # Five-fold cross-validation
    # ----------------------------------------------

    for fold_number, (fit_idx, score_idx) in enumerate(
        cv_splits,
        start=1
    ):

        print(
            f"  Starting fold {fold_number}/{CV_FOLDS}...",
            flush=True
        )

        model = RandomForestClassifier(
            **parameters,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        X_fit = X_train.iloc[fit_idx]
        y_fit = y_train.iloc[fit_idx]

        X_score = X_train.iloc[score_idx]
        y_score = y_train.iloc[score_idx]

        model.fit(X_fit, y_fit)

        predictions = model.predict(X_score)

        probabilities = model.predict_proba(X_score)[:, 1]

        metrics = calculate_metrics(
            y_score,
            predictions,
            probabilities
        )

        fold_metrics.append(metrics)

        print(
            f"  Fold {fold_number} completed | "
            f"ROC-AUC: {metrics['roc_auc']:.4f}",
            flush=True
        )

    # ----------------------------------------------
    # Aggregate cross-validation results
    # ----------------------------------------------

    fold_df = pd.DataFrame(fold_metrics)

    result = {
        "candidate": candidate_number,

        "parameters": json.dumps(parameters),

        "mean_roc_auc": fold_df["roc_auc"].mean(),

        "std_roc_auc": fold_df["roc_auc"].std(ddof=0),

        "mean_average_precision":
            fold_df["average_precision"].mean(),

        "mean_f1":
            fold_df["f1_score"].mean(),

        "mean_balanced_accuracy":
            fold_df["balanced_accuracy"].mean(),

        "mean_mcc":
            fold_df["mcc"].mean(),

        "candidate_time_seconds":
            perf_counter() - candidate_start
    }

    candidate_results.append(result)

    # Save results after every completed candidate.
    progress_df = pd.DataFrame(candidate_results)

    progress_df.to_csv(
        RESULT_DIR / "cross_validation_progress.csv",
        index=False
    )

    print(
        f"\nCandidate {candidate_number} completed | "
        f"Mean ROC-AUC: {result['mean_roc_auc']:.4f} | "
        f"Time: {result['candidate_time_seconds']:.2f}s",
        flush=True
    )


# ==================================================
# 9. SELECT BEST HYPERPARAMETERS
# ==================================================

print("\nSelecting the best configuration...", flush=True)

cv_results = pd.DataFrame(candidate_results)

cv_results = cv_results.sort_values(
    by=["mean_roc_auc", "mean_average_precision"],
    ascending=False
)

best_row = cv_results.iloc[0]

best_parameters = json.loads(
    best_row["parameters"]
)

print("\nBest cross-validation ROC-AUC:",
      round(best_row["mean_roc_auc"], 4))

print("Best parameters:", best_parameters)


# ==================================================
# 10. REFIT BEST MODEL ON FULL TRAINING DATA
# ==================================================

print("\nRefitting best Random Forest on full training data...")

best_model = RandomForestClassifier(
    **best_parameters,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

best_model.fit(X_train, y_train)

MODEL_PATH = MODEL_DIR / "Random_Forest_tuned.joblib"

joblib.dump(best_model, MODEL_PATH)

# Save best hyperparameters.
with open(
    RESULT_DIR / "best_params.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        best_parameters,
        file,
        indent=4
    )


# ==================================================
# 11. VALIDATION EVALUATION
# ==================================================

print("\nEvaluating on validation data...")

validation_predictions = best_model.predict(
    X_validation
)

validation_scores = best_model.predict_proba(
    X_validation
)[:, 1]

validation_metrics = calculate_metrics(
    y_validation,
    validation_predictions,
    validation_scores
)

validation_metrics.update({
    "model": "Random_Forest",

    "cv_best_roc_auc": float(
        best_row["mean_roc_auc"]
    ),

    "cv_std_roc_auc": float(
        best_row["std_roc_auc"]
    ),

    "best_parameters": best_parameters
})


# ==================================================
# 12. SAVE VALIDATION RESULTS
# ==================================================

pd.DataFrame({
    "source_index": validation_data["source_index"].values,
    "y_true": y_validation.values,
    "y_pred": validation_predictions,
    "positive_class_score": validation_scores
}).to_csv(
    RESULT_DIR / "validation_predictions.csv",
    index=False
)

with open(
    RESULT_DIR / "validation_metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        validation_metrics,
        file,
        indent=4
    )


# Save confusion matrix.
cm = confusion_matrix(
    y_validation,
    validation_predictions,
    labels=[0, 1]
)

pd.DataFrame(
    cm,
    index=["actual_0", "actual_1"],
    columns=["predicted_0", "predicted_1"]
).to_csv(
    RESULT_DIR / "confusion_matrix.csv"
)

# Save complete candidate results.
cv_results.to_csv(
    RESULT_DIR / "cross_validation_results.csv",
    index=False
)


# ==================================================
# 13. FINAL SUMMARY
# ==================================================

total_time = perf_counter() - overall_start

print("\n" + "=" * 70)
print("RANDOM FOREST OPTIMIZATION COMPLETED")
print("=" * 70)

print("\nBest parameters:")
print(json.dumps(best_parameters, indent=4))

print("\nCross-validation ROC-AUC:",
      round(best_row["mean_roc_auc"], 4))

print("\nValidation performance:")

for metric, value in validation_metrics.items():

    if isinstance(value, float):
        print(f"{metric}: {value:.4f}")

print("\nConfusion matrix:")
print(cm)

print("\nTotal optimization time:",
      round(total_time / 60, 2), "minutes")

print("\nSaved model:", MODEL_PATH)

print("Saved results:", RESULT_DIR)

print("\nIndependent test set was not used.")
print("Random Forest optimization completed successfully.")
