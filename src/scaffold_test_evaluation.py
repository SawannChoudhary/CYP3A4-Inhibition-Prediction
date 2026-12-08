"""
Final independent test evaluation using the scaffold split.

The models must already be trained and selected using scaffold
training and validation data.

The scaffold test partition is used only for final evaluation.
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
    RocCurveDisplay,
    PrecisionRecallDisplay,
)


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURES_PATH = (
    ROOT / "data" / "processed" / "molecular_features.csv"
)

SPLIT_PATH = (
    ROOT / "data" / "processed" / "splits" / "scaffold_split.csv"
)

MODEL_DIR = ROOT / "models"

OUTPUT_DIR = (
    ROOT / "results" / "scaffold_evaluation" / "final_test"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.5

DESCRIPTOR_COLUMNS = [
    "molecular_weight",
    "logP",
    "TPSA",
    "HBD",
    "HBA",
    "rotatable_bonds",
    "aromatic_rings",
]

MODEL_FILES = {
    "Logistic_Regression": (
        "Logistic_Regression_scaffold_tuned.joblib"
    ),
    "Random_Forest": (
        "Random_Forest_scaffold_tuned.joblib"
    ),
    "XGBoost": (
        "XGBoost_scaffold_tuned.joblib"
    ),
}

# This model was selected before opening the scaffold test set.
PRIMARY_MODEL = "XGBoost"


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n" + "=" * 65)
print("FINAL SCAFFOLD TEST EVALUATION")
print("=" * 65)

print("\n[1/6] Loading features and scaffold assignments...")

features = pd.read_csv(FEATURES_PATH)
splits = pd.read_csv(SPLIT_PATH)

fingerprint_columns = sorted(
    column for column in features.columns
    if column.startswith("morgan_")
)

feature_columns = DESCRIPTOR_COLUMNS + fingerprint_columns

if len(DESCRIPTOR_COLUMNS) != 7:
    raise ValueError("Expected seven descriptor columns.")

if len(fingerprint_columns) != 2048:
    raise ValueError(
        f"Expected 2048 fingerprints, found {len(fingerprint_columns)}."
    )

if features["source_index"].duplicated().any():
    raise ValueError("Duplicate source_index in feature matrix.")

if splits["source_index"].duplicated().any():
    raise ValueError("Duplicate source_index in scaffold split.")

data = splits.merge(
    features,
    on="source_index",
    how="left",
    suffixes=("_split", "_features"),
    indicator=True,
    validate="one_to_one",
)

if not (data["_merge"] == "both").all():
    raise ValueError("Some split records could not be matched to features.")

if not (data["Y_split"] == data["Y_features"]).all():
    raise ValueError("Label mismatch between split file and features.")

if data[feature_columns].isna().any().any():
    raise ValueError("Missing molecular feature values detected.")

data = data.drop(columns=["_merge"])


# ============================================================
# 3. VERIFY TEST SET IS INDEPENDENT
# ============================================================

print("\n[2/6] Checking scaffold separation...")

train_scaffolds = set(
    data.loc[data["split"] == "train", "scaffold_id"]
)

validation_scaffolds = set(
    data.loc[data["split"] == "validation", "scaffold_id"]
)

test_scaffolds = set(
    data.loc[data["split"] == "test", "scaffold_id"]
)

if train_scaffolds & test_scaffolds:
    raise ValueError("Test scaffold overlap with training data.")

if validation_scaffolds & test_scaffolds:
    raise ValueError("Test scaffold overlap with validation data.")

print("No scaffold overlap with training or validation data.")

test_data = (
    data.loc[data["split"] == "test"]
    .reset_index(drop=True)
)

X_test = test_data[feature_columns]
y_test = test_data["Y_features"].astype(int).to_numpy()

print(f"\nTest compounds: {len(test_data)}")
print("\nTest class distribution:")
print(pd.Series(y_test).value_counts().sort_index())


# ============================================================
# 4. METRIC CALCULATION
# ============================================================

def calculate_metrics(y_true, probabilities):

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    return {
        "accuracy": accuracy_score(y_true, predictions),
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
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(
            y_true, probabilities
        ),
        "mcc": matthews_corrcoef(y_true, predictions),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


# ============================================================
# 5. LOAD MODELS AND EVALUATE
# ============================================================

print("\n[3/6] Loading scaffold-trained models...")

comparison_rows = []
prediction_data = pd.DataFrame({
    "source_index": test_data["source_index"],
    "scaffold_id": test_data["scaffold_id"],
    "y_true": y_test,
})

roc_data = []
pr_data = []

for model_name, filename in MODEL_FILES.items():

    model_path = MODEL_DIR / filename

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    print(f"\nEvaluating {model_name}...")

    model = joblib.load(model_path)

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    metrics = calculate_metrics(
        y_test,
        probabilities,
    )

    comparison_rows.append({
        "model": model_name,
        **metrics,
    })

    prediction_data[
        f"{model_name}_probability"
    ] = probabilities

    prediction_data[
        f"{model_name}_prediction"
    ] = predictions

    confusion = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    confusion_df = pd.DataFrame(
        confusion,
        index=["Actual_0", "Actual_1"],
        columns=["Predicted_0", "Predicted_1"],
    )

    confusion_df.to_csv(
        OUTPUT_DIR / f"{model_name}_confusion_matrix.csv"
    )

    roc_data.append(
        (model_name, probabilities)
    )

    pr_data.append(
        (model_name, probabilities)
    )

    print("\nMetrics:")

    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.4f}")


# ============================================================
# 6. SAVE COMPARISON AND PREDICTIONS
# ============================================================

print("\n[4/6] Saving results...")

comparison_df = pd.DataFrame(comparison_rows)

comparison_df.to_csv(
    OUTPUT_DIR / "scaffold_test_comparison.csv",
    index=False,
)

prediction_data.to_csv(
    OUTPUT_DIR / "scaffold_test_predictions.csv",
    index=False,
)

print("\nSCAFFOLD TEST COMPARISON:")

print(
    comparison_df[
        [
            "model",
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "specificity",
            "f1",
            "roc_auc",
            "average_precision",
            "mcc",
        ]
    ].to_string(index=False)
)


# ============================================================
# 7. ROC CURVE
# ============================================================

print("\n[5/6] Generating performance curves...")

plt.figure(figsize=(8, 6))

for model_name, probabilities in roc_data:

    RocCurveDisplay.from_predictions(
        y_test,
        probabilities,
        name=model_name,
        ax=plt.gca(),
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random classifier",
)

plt.title("Scaffold Test ROC Curves")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "scaffold_test_roc_curves.png",
    dpi=300,
)

plt.close()


# ============================================================
# 8. PRECISION-RECALL CURVE
# ============================================================

plt.figure(figsize=(8, 6))

for model_name, probabilities in pr_data:

    PrecisionRecallDisplay.from_predictions(
        y_test,
        probabilities,
        name=model_name,
        ax=plt.gca(),
    )

plt.title("Scaffold Test Precision-Recall Curves")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "scaffold_test_precision_recall.png",
    dpi=300,
)

plt.close()


# ============================================================
# 9. FINAL REPORT
# ============================================================

print("\n[6/6] Writing final report...")

primary_row = comparison_df.loc[
    comparison_df["model"] == PRIMARY_MODEL
].iloc[0]

report = [
    "FINAL SCAFFOLD TEST EVALUATION",
    "=" * 55,
    "",
    f"Test compounds: {len(test_data)}",
    f"Test scaffolds: {len(test_scaffolds)}",
    f"Features: {len(feature_columns)}",
    f"Prediction threshold: {THRESHOLD}",
    "",
    "Primary model selected before test evaluation:",
    PRIMARY_MODEL,
    "",
    "Primary model test results:",
    primary_row.to_string(),
    "",
    "Comparative results:",
    comparison_df.to_string(index=False),
    "",
    "The scaffold test set was not used for model training,",
    "hyperparameter tuning, or model selection.",
    "",
    "The primary model was selected using scaffold validation",
    "ROC-AUC before this final test evaluation.",
]

report_text = "\n".join(report)

with open(
    OUTPUT_DIR / "scaffold_test_evaluation_report.txt",
    "w",
    encoding="utf-8",
) as file:
    file.write(report_text)

print("\n" + report_text)

print("\n" + "=" * 65)
print("FINAL SCAFFOLD TEST EVALUATION COMPLETED")
print("=" * 65)

print(f"\nResults saved to: {OUTPUT_DIR}")