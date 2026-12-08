
"""
CYP3A4 Inhibition Prediction
Unified Comparison of Optimized Models

Models:
1. Logistic Regression
2. Random Forest
3. XGBoost

All models are evaluated on the same random validation set.

The independent test set remains untouched.
"""

from pathlib import Path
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

BASE_RESULT_DIR = (
    ROOT / "results"
    / "hyperparameter_tuning"
)

OUTPUT_DIR = (
    ROOT / "results"
    / "model_comparison"
    / "optimized_validation"
)

FIGURE_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. MODEL FILES AND CV RESULT LOCATIONS
# ==================================================

MODEL_PATHS = {
    "Logistic_Regression":
        MODEL_DIR / "Logistic_Regression_tuned.joblib",

    "Random_Forest":
        MODEL_DIR / "Random_Forest_tuned.joblib",

    "XGBoost":
        MODEL_DIR / "XGBoost_tuned.joblib"
}

CV_RESULT_PATHS = {
    "Logistic_Regression":
        BASE_RESULT_DIR / "cross_validation_progress.csv",

    "Random_Forest":
        BASE_RESULT_DIR / "Random_Forest"
        / "cross_validation_results.csv",

    "XGBoost":
        BASE_RESULT_DIR / "XGBoost"
        / "cross_validation_results.csv"
}


# ==================================================
# 3. DEFINE FEATURE COLUMNS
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
# 4. LOAD AND VALIDATE DATA
# ==================================================

print("\nLoading molecular feature matrix...")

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
        "Expected 2048 Morgan fingerprint features."
    )

feature_columns = (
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

data = data.drop(columns=["Y_split"])

if data[feature_columns].isnull().any().any():
    raise ValueError("Missing values found in molecular features.")

if not np.isfinite(
    data[feature_columns].to_numpy(dtype=np.float32)
).all():
    raise ValueError("Non-finite features detected.")

validation_data = data[
    data["split"] == "validation"
].copy()

X_validation = validation_data[
    feature_columns
].astype(np.float32)

y_validation = validation_data["Y"].astype(int)

print("Total compounds:", len(data))
print("Validation compounds:", len(validation_data))
print("Number of features:", len(feature_columns))


# ==================================================
# 5. LOAD CROSS-VALIDATION RESULTS
# ==================================================

def get_cv_summary(model_name, path):
    """
    Retrieve the best candidate's cross-validation
    ROC-AUC and fold-to-fold standard deviation.
    """

    if not path.exists():
        print(
            f"Warning: CV result file missing for {model_name}: "
            f"{path}"
        )

        return np.nan, np.nan

    cv_results = pd.read_csv(path)

    required = {"mean_roc_auc", "std_roc_auc"}

    if not required.issubset(cv_results.columns):
        print(f"Warning: CV columns missing for {model_name}.")
        return np.nan, np.nan

    # The original combined tuning file contains
    # results from multiple models.
    if "model" in cv_results.columns:
        cv_results = cv_results[
            cv_results["model"] == model_name
        ]

    if cv_results.empty:
        print(f"Warning: No CV records found for {model_name}.")
        return np.nan, np.nan

    best_row = cv_results.loc[
        cv_results["mean_roc_auc"].idxmax()
    ]

    return (
        float(best_row["mean_roc_auc"]),
        float(best_row["std_roc_auc"])
    )


# ==================================================
# 6. DEFINE METRIC CALCULATION
# ==================================================

def evaluate_model(y_true, predictions, probabilities):
    """Calculate classification metrics."""

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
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
        )
    }

    return metrics, (tn, fp, fn, tp)


# ==================================================
# 7. EVALUATE ALL OPTIMIZED MODELS
# ==================================================

comparison_results = []
prediction_records = []
roc_data = {}
pr_data = {}

for model_name, model_path in MODEL_PATHS.items():

    print("\n" + "=" * 60)
    print("Evaluating:", model_name)
    print("=" * 60)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    # Load independently optimized model.
    model = joblib.load(model_path)

    # Generate predictions.
    predictions = model.predict(X_validation)

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            f"{model_name} does not provide predict_proba."
        )

    probabilities = model.predict_proba(
        X_validation
    )[:, 1]

    metrics, confusion_values = evaluate_model(
        y_validation,
        predictions,
        probabilities
    )

    cv_mean, cv_std = get_cv_summary(
        model_name,
        CV_RESULT_PATHS[model_name]
    )

    tn, fp, fn, tp = confusion_values

    metrics.update({
        "model": model_name,
        "cv_best_roc_auc": cv_mean,
        "cv_std_roc_auc": cv_std,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp
    })

    comparison_results.append(metrics)

    # Store individual predictions.
    prediction_records.append(
        pd.DataFrame({
            "source_index":
                validation_data["source_index"].values,

            "model":
                model_name,

            "y_true":
                y_validation.values,

            "y_pred":
                predictions,

            "positive_class_score":
                probabilities
        })
    )

    # Calculate ROC curve.
    fpr, tpr, _ = roc_curve(
        y_validation,
        probabilities
    )

    roc_data[model_name] = (fpr, tpr)

    # Calculate precision-recall curve.
    precision_values, recall_values, _ = (
        precision_recall_curve(
            y_validation,
            probabilities
        )
    )

    pr_data[model_name] = (
        recall_values,
        precision_values
    )

    print("Validation ROC-AUC:", round(metrics["roc_auc"], 4))
    print("Validation F1-score:", round(metrics["f1_score"], 4))
    print("Validation MCC:", round(metrics["mcc"], 4))


# ==================================================
# 8. SAVE MODEL COMPARISON
# ==================================================

comparison_df = pd.DataFrame(
    comparison_results
)

comparison_df = comparison_df.sort_values(
    by="roc_auc",
    ascending=False
)

comparison_df.to_csv(
    OUTPUT_DIR / "optimized_model_comparison.csv",
    index=False
)

# Save predictions from every model.
predictions_df = pd.concat(
    prediction_records,
    ignore_index=True
)

predictions_df.to_csv(
    OUTPUT_DIR / "validation_predictions_all_models.csv",
    index=False
)


# ==================================================
# 9. SAVE CONFUSION MATRICES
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
        OUTPUT_DIR / f"{model_name}_confusion_matrix.csv"
    )


# ==================================================
# 10. GENERATE ROC CURVE COMPARISON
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
plt.title("ROC Curve Comparison: Optimized Models")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "optimized_models_roc_curve.png",
    dpi=300
)

plt.close()


# ==================================================
# 11. GENERATE PRECISION-RECALL CURVE COMPARISON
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
plt.title("Precision-Recall Curve: Optimized Models")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "optimized_models_precision_recall.png",
    dpi=300
)

plt.close()


# ==================================================
# 12. SAVE A COMPARISON REPORT
# ==================================================

report_lines = [
    "OPTIMIZED CYP3A4 MODEL COMPARISON",
    "=" * 50,
    "",
    f"Validation records: {len(validation_data)}",
    f"Molecular features: {len(feature_columns)}",
    "",
    "Validation performance:",
    comparison_df[
        [
            "model",
            "cv_best_roc_auc",
            "cv_std_roc_auc",
            "accuracy",
            "f1_score",
            "roc_auc",
            "average_precision",
            "mcc"
        ]
    ].round(4).to_string(index=False),
    "",
    "Note:",
    "The independent test set was not used in this comparison."
]

with open(
    OUTPUT_DIR / "comparison_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write("\n".join(report_lines))


# ==================================================
# 13. DISPLAY FINAL RESULTS
# ==================================================

display_columns = [
    "model",
    "cv_best_roc_auc",
    "cv_std_roc_auc",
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

print("\n" + "=" * 100)
print("FINAL OPTIMIZED MODEL COMPARISON")
print("=" * 100)

print(
    comparison_df[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\nCurrent leading model based on validation ROC-AUC:")
print(comparison_df.iloc[0]["model"])

print("\nComparison completed successfully.")
print("Results directory:", OUTPUT_DIR)
print("ROC and precision-recall figures saved.")
print("Independent test set remains untouched.")
