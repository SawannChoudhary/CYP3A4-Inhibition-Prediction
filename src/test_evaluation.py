
"""
CYP3A4 Inhibition Prediction
Independent Test Set Evaluation

Purpose:
Evaluate the three optimized classifiers on the
previously untouched random test set.

Models:
1. Logistic Regression
2. Random Forest
3. XGBoost

Important:
- No model fitting takes place in this script.
- No hyperparameter tuning takes place.
- The independent test set is used only for evaluation.
- All models are evaluated on identical compounds.
"""

from pathlib import Path
from time import perf_counter
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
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

OUTPUT_DIR = (
    ROOT / "results"
    / "test_evaluation"
)

FIGURE_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATHS = {
    "Logistic_Regression":
        MODEL_DIR / "Logistic_Regression_tuned.joblib",

    "Random_Forest":
        MODEL_DIR / "Random_Forest_tuned.joblib",

    "XGBoost":
        MODEL_DIR / "XGBoost_tuned.joblib"
}


# ==================================================
# 2. DEFINE MOLECULAR FEATURES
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
# 3. LOAD AND VALIDATE DATA
# ==================================================

print("\nLoading molecular feature matrix...", flush=True)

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
        f"Expected 2048 Morgan fingerprints, "
        f"found {len(fingerprint_columns)}."
    )

FEATURE_COLUMNS = (
    DESCRIPTOR_COLUMNS + fingerprint_columns
)

# Merge feature records with their original split assignments.
data = features.merge(
    splits[["source_index", "split", "Y"]],
    on="source_index",
    how="inner",
    suffixes=("", "_split"),
    validate="one_to_one"
)

if len(data) != len(features):
    raise ValueError(
        "Feature records and split assignments do not match."
    )

if not (data["Y"] == data["Y_split"]).all():
    raise ValueError(
        "Target labels differ between the feature and split files."
    )

data = data.drop(columns=["Y_split"])

if data[FEATURE_COLUMNS].isnull().any().any():
    raise ValueError("Missing molecular features detected.")

if not np.isfinite(
    data[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
).all():
    raise ValueError("Non-finite feature values detected.")


# ==================================================
# 4. SELECT INDEPENDENT TEST DATA
# ==================================================

test_data = data[
    data["split"] == "test"
].copy()

X_test = test_data[FEATURE_COLUMNS].astype(np.float32)
y_test = test_data["Y"].astype(int)

if len(test_data) != 1850:
    raise ValueError(
        f"Expected 1850 random test compounds, "
        f"found {len(test_data)}."
    )

print("\nIndependent test set information")
print("---------------------------------")
print("Test compounds:", len(X_test))
print("Number of molecular features:", len(FEATURE_COLUMNS))

print("\nTest class distribution:")
print(y_test.value_counts())


# ==================================================
# 5. DEFINE EVALUATION FUNCTION
# ==================================================

def evaluate_model(y_true, predictions, probabilities):
    """Calculate independent test-set classification metrics."""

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

    metrics = {
        "accuracy": accuracy_score(
            y_true, predictions
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),

        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),

        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),

        "specificity": specificity,

        "f1_score": f1_score(
            y_true, predictions, zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_true, probabilities
        ),

        "average_precision": average_precision_score(
            y_true, probabilities
        ),

        "mcc": matthews_corrcoef(
            y_true, predictions
        ),

        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp)
    }

    return metrics


# ==================================================
# 6. EVALUATE ALL OPTIMIZED MODELS
# ==================================================

comparison_results = []
prediction_records = []

roc_data = {}
pr_data = {}

for model_name, model_path in MODEL_PATHS.items():

    print("\n" + "=" * 65)
    print("TESTING:", model_name)
    print("=" * 65, flush=True)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Optimized model not found: {model_path}"
        )

    # Load the previously trained model.
    model = joblib.load(model_path)

    # Start prediction timer.
    start_time = perf_counter()

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    prediction_time = perf_counter() - start_time

    # Calculate independent test metrics.
    metrics = evaluate_model(
        y_test,
        predictions,
        probabilities
    )

    metrics["model"] = model_name
    metrics["prediction_time_seconds"] = prediction_time

    comparison_results.append(metrics)

    # Save individual predictions.
    prediction_records.append(
        pd.DataFrame({
            "source_index": test_data["source_index"].values,
            "model": model_name,
            "y_true": y_test.values,
            "y_pred": predictions,
            "positive_class_score": probabilities
        })
    )

    # Generate ROC curve coordinates.
    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities
    )

    roc_data[model_name] = (fpr, tpr)

    # Generate precision-recall curve coordinates.
    precision_values, recall_values, _ = (
        precision_recall_curve(
            y_test,
            probabilities
        )
    )

    pr_data[model_name] = (
        recall_values,
        precision_values
    )

    print(
        "Test accuracy:",
        round(metrics["accuracy"], 4)
    )

    print(
        "Test F1-score:",
        round(metrics["f1_score"], 4)
    )

    print(
        "Test ROC-AUC:",
        round(metrics["roc_auc"], 4)
    )


# ==================================================
# 7. SAVE TEST COMPARISON
# ==================================================

comparison_df = pd.DataFrame(comparison_results)

comparison_df = comparison_df.sort_values(
    by="roc_auc",
    ascending=False
)

comparison_df.to_csv(
    OUTPUT_DIR / "test_model_comparison.csv",
    index=False
)

predictions_df = pd.concat(
    prediction_records,
    ignore_index=True
)

predictions_df.to_csv(
    OUTPUT_DIR / "test_predictions_all_models.csv",
    index=False
)


# ==================================================
# 8. SAVE CONFUSION MATRICES
# ==================================================

for model_name in MODEL_PATHS:

    subset = predictions_df[
        predictions_df["model"] == model_name
    ]

    cm = confusion_matrix(
        subset["y_true"],
        subset["y_pred"],
        labels=[0, 1]
    )

    cm_df = pd.DataFrame(
        cm,
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"]
    )

    cm_df.to_csv(
        OUTPUT_DIR / f"{model_name}_test_confusion_matrix.csv"
    )


# ==================================================
# 9. PLOT ROC CURVES
# ==================================================

plt.figure(figsize=(8, 6))

for model_name, (fpr, tpr) in roc_data.items():

    auc_value = comparison_df.loc[
        comparison_df["model"] == model_name,
        "roc_auc"
    ].iloc[0]

    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC={auc_value:.4f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Independent Test Set: ROC Curves")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "test_roc_curves.png",
    dpi=300
)

plt.close()


# ==================================================
# 10. PLOT PRECISION-RECALL CURVES
# ==================================================

plt.figure(figsize=(8, 6))

for model_name, (recall_values, precision_values) in pr_data.items():

    ap_value = comparison_df.loc[
        comparison_df["model"] == model_name,
        "average_precision"
    ].iloc[0]

    plt.plot(
        recall_values,
        precision_values,
        label=f"{model_name} (AP={ap_value:.4f})"
    )

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Independent Test Set: Precision-Recall Curves")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "test_precision_recall_curves.png",
    dpi=300
)

plt.close()


# ==================================================
# 11. GENERATE TEST EVALUATION REPORT
# ==================================================

report = [
    "CYP3A4 INDEPENDENT TEST EVALUATION",
    "=" * 55,
    "",
    f"Test compounds: {len(test_data)}",
    f"Input features: {len(FEATURE_COLUMNS)}",
    "",
    "Model comparison:",
    comparison_df[
        [
            "model",
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "specificity",
            "f1_score",
            "roc_auc",
            "average_precision",
            "mcc"
        ]
    ].round(4).to_string(index=False),
    "",
    "Experimental integrity:",
    "No model was fitted using the test set.",
    "No hyperparameter tuning was performed using the test set.",
    "All models were evaluated on identical test compounds."
]

with open(
    OUTPUT_DIR / "test_evaluation_report.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("\n".join(report))


# ==================================================
# 12. FINAL RESULTS
# ==================================================

display_columns = [
    "model",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1_score",
    "roc_auc",
    "average_precision",
    "mcc",
    "prediction_time_seconds"
]

print("\n" + "=" * 110)
print("FINAL INDEPENDENT TEST RESULTS")
print("=" * 110)

print(
    comparison_df[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\nIndependent test evaluation completed successfully.")
print("No model training or hyperparameter tuning was performed.")
print("Results saved in:", OUTPUT_DIR)
