"""
Scaffold-aware hyperparameter tuning and model selection
for CYP3A4 inhibition prediction.

Important:
- Uses scaffold training data for grouped cross-validation.
- Uses scaffold validation data for model assessment.
- Does NOT use the scaffold test partition.
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rdkit import Chem

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.model_selection import (
    StratifiedGroupKFold,
    ParameterGrid,
    ParameterSampler,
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
    confusion_matrix,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURES_PATH = ROOT / "data" / "processed" / "molecular_features.csv"
SPLIT_PATH = ROOT / "data" / "processed" / "splits" / "scaffold_split.csv"

MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results" / "scaffold_evaluation" / "model_selection"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5
N_ITER = 8

DESCRIPTOR_COLUMNS = [
    "molecular_weight",
    "logP",
    "TPSA",
    "HBD",
    "HBA",
    "rotatable_bonds",
    "aromatic_rings",
]


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

print("\n" + "=" * 65)
print("SCAFFOLD-AWARE CYP3A4 MODEL SELECTION")
print("=" * 65)

print("\n[1/7] Loading molecular features and scaffold assignments...")

features = pd.read_csv(FEATURES_PATH)
splits = pd.read_csv(SPLIT_PATH)

if features["source_index"].duplicated().any():
    raise ValueError("Duplicate source_index values in feature matrix.")

if splits["source_index"].duplicated().any():
    raise ValueError("Duplicate source_index values in scaffold split.")

if splits["scaffold_id"].isna().any():
    raise ValueError("Missing scaffold_id values found.")

if not {"source_index", "scaffold_id", "split", "Y"}.issubset(splits.columns):
    raise ValueError("The scaffold split file is missing required columns.")

# Identify Morgan fingerprint columns.
fingerprint_columns = sorted(
    column for column in features.columns
    if column.startswith("morgan_")
)

# Verify expected molecular feature counts.
if len(DESCRIPTOR_COLUMNS) != 7:
    raise ValueError("Expected seven molecular descriptor columns.")

if len(fingerprint_columns) != 2048:
    raise ValueError(
        f"Expected 2048 Morgan fingerprint columns, found {len(fingerprint_columns)}."
    )

feature_columns = DESCRIPTOR_COLUMNS + fingerprint_columns

missing_columns = [
    column for column in feature_columns
    if column not in features.columns
]

if missing_columns:
    raise ValueError(f"Missing feature columns: {missing_columns[:10]}")

# Merge using source_index to preserve the original assignments.
data = splits.merge(
    features,
    on="source_index",
    how="left",
    validate="one_to_one",
    suffixes=("_split", "_features"),
    indicator=True,
)

if not (data["_merge"] == "both").all():
    raise ValueError("Some scaffold split records could not be matched to features.")

if not (data["Y_split"] == data["Y_features"]).all():
    raise ValueError("Label mismatch between scaffold split and feature matrix.")

data = data.drop(columns=["_merge"])

# Confirm that every molecular feature is present.
if data[feature_columns].isna().any().any():
    raise ValueError("Missing values detected in molecular feature columns.")

print(f"Total compounds: {len(data)}")
print(f"Molecular features: {len(feature_columns)}")
print(f"Descriptors: {len(DESCRIPTOR_COLUMNS)}")
print(f"Morgan fingerprints: {len(fingerprint_columns)}")


# ============================================================
# 3. VERIFY SCAFFOLD SEPARATION
# ============================================================

print("\n[2/7] Verifying scaffold separation...")

train_scaffolds = set(
    data.loc[data["split"] == "train", "scaffold_id"].astype(str)
)

validation_scaffolds = set(
    data.loc[data["split"] == "validation", "scaffold_id"].astype(str)
)

test_scaffolds = set(
    data.loc[data["split"] == "test", "scaffold_id"].astype(str)
)

if train_scaffolds & validation_scaffolds:
    raise ValueError("Scaffold overlap between training and validation.")

if train_scaffolds & test_scaffolds:
    raise ValueError("Scaffold overlap between training and test.")

if validation_scaffolds & test_scaffolds:
    raise ValueError("Scaffold overlap between validation and test.")

print("Training, validation, and test scaffolds are disjoint.")

# We will only use the training and validation partitions below.
train_data = (
    data.loc[data["split"] == "train"]
    .reset_index(drop=True)
)

validation_data = (
    data.loc[data["split"] == "validation"]
    .reset_index(drop=True)
)

print(f"\nTraining compounds: {len(train_data)}")
print(f"Validation compounds: {len(validation_data)}")

print("\nTraining class distribution:")
print(train_data["Y_features"].value_counts().sort_index())

print("\nValidation class distribution:")
print(validation_data["Y_features"].value_counts().sort_index())


# ============================================================
# 4. PREPARE FEATURES AND LABELS
# ============================================================

X_train = train_data[feature_columns]
y_train = train_data["Y_features"].astype(int).to_numpy()
groups_train = train_data["scaffold_id"].astype(str).to_numpy()

X_validation = validation_data[feature_columns]
y_validation = validation_data["Y_features"].astype(int).to_numpy()

# Five-fold stratified grouped CV.
cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

folds = list(
    cv.split(X_train, y_train, groups=groups_train)
)

# Additional check: no scaffold is shared between folds.
for fold_number, (fit_indices, validation_indices) in enumerate(folds, start=1):

    fold_train_groups = set(groups_train[fit_indices])
    fold_validation_groups = set(groups_train[validation_indices])

    if fold_train_groups & fold_validation_groups:
        raise ValueError(
            f"Scaffold leakage detected in CV fold {fold_number}."
        )

print(f"\nGenerated {len(folds)} scaffold-grouped CV folds.")
print("No scaffold overlap detected between CV folds.")


# ============================================================
# 5. HYPERPARAMETER SEARCH SPACES
# ============================================================

search_spaces = {

    "Logistic_Regression": {
        "C": [0.01, 0.1, 1.0, 10.0],
        "class_weight": [None, "balanced"],
    },

    "Random_Forest": {
        "n_estimators": [300, 500],
        "max_depth": [None, 20, 40],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
        "max_features": ["sqrt", 0.2],
        "class_weight": [None, "balanced"],
    },

    "XGBoost": {
        "n_estimators": [300, 500],
        "max_depth": [4, 6],
        "learning_rate": [0.03, 0.05],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "min_child_weight": [1, 3],
        "gamma": [0.0, 0.3],
        "reg_lambda": [1, 10],
    },
}


# ============================================================
# 6. MODEL CONSTRUCTION
# ============================================================

def build_model(model_name, parameters):
    """
    Build a preprocessing and classifier pipeline.

    Descriptor scaling is applied only to Logistic Regression.
    Tree-based models receive the original numerical descriptors.
    Morgan fingerprints are passed through unchanged.
    """

    descriptor_transformer = (
        StandardScaler()
        if model_name == "Logistic_Regression"
        else "passthrough"
    )

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "descriptors",
                descriptor_transformer,
                DESCRIPTOR_COLUMNS,
            ),
            (
                "fingerprints",
                "passthrough",
                fingerprint_columns,
            ),
        ],
        remainder="drop",
    )

    if model_name == "Logistic_Regression":

        classifier = LogisticRegression(
            C=float(parameters["C"]),
            class_weight=parameters["class_weight"],
            max_iter=5000,
            solver="lbfgs",
            random_state=RANDOM_STATE,
        )

    elif model_name == "Random_Forest":

        classifier = RandomForestClassifier(
            n_estimators=int(parameters["n_estimators"]),
            max_depth=parameters["max_depth"],
            min_samples_split=int(parameters["min_samples_split"]),
            min_samples_leaf=int(parameters["min_samples_leaf"]),
            max_features=parameters["max_features"],
            class_weight=parameters["class_weight"],
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    elif model_name == "XGBoost":

        classifier = XGBClassifier(
            n_estimators=int(parameters["n_estimators"]),
            max_depth=int(parameters["max_depth"]),
            learning_rate=float(parameters["learning_rate"]),
            subsample=float(parameters["subsample"]),
            colsample_bytree=float(parameters["colsample_bytree"]),
            min_child_weight=int(parameters["min_child_weight"]),
            gamma=float(parameters["gamma"]),
            reg_lambda=float(parameters["reg_lambda"]),
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("classifier", classifier),
        ]
    )


# ============================================================
# 7. METRIC CALCULATION
# ============================================================

def calculate_metrics(y_true, probabilities, threshold=0.5):

    predictions = (
        probabilities >= threshold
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
# 8. GROUPED CV HYPERPARAMETER TUNING
# ============================================================

print("\n[3/7] Starting scaffold-aware hyperparameter tuning...")

comparison_rows = []
roc_plot_data = []
pr_plot_data = []

for model_name, search_space in search_spaces.items():

    print("\n" + "-" * 65)
    print(f"MODEL: {model_name}")
    print("-" * 65)

    model_result_dir = RESULT_DIR / model_name
    model_result_dir.mkdir(parents=True, exist_ok=True)

    # Generate candidates.
    if model_name == "Logistic_Regression":

        candidates = list(
            ParameterGrid(search_space)
        )

    else:

        candidates = list(
            ParameterSampler(
                search_space,
                n_iter=N_ITER,
                random_state=RANDOM_STATE,
            )
        )

    print(f"Number of hyperparameter candidates: {len(candidates)}")

    progress_rows = []
    candidate_rows = []

    # Evaluate each candidate using the same grouped CV folds.
    for candidate_number, parameters in enumerate(candidates, start=1):

        print(
            f"\nCandidate {candidate_number}/{len(candidates)}"
        )
        print(f"Parameters: {parameters}")

        fold_scores = []

        for fold_number, (fit_indices, evaluation_indices) in enumerate(
            folds,
            start=1,
        ):

            X_fold_train = X_train.iloc[fit_indices]
            X_fold_validation = X_train.iloc[evaluation_indices]

            y_fold_train = y_train[fit_indices]
            y_fold_validation = y_train[evaluation_indices]

            model = build_model(
                model_name,
                parameters,
            )

            model.fit(
                X_fold_train,
                y_fold_train,
            )

            probabilities = model.predict_proba(
                X_fold_validation
            )[:, 1]

            fold_roc_auc = roc_auc_score(
                y_fold_validation,
                probabilities,
            )

            fold_scores.append(fold_roc_auc)

            progress_rows.append({
                "candidate": candidate_number,
                "fold": fold_number,
                "parameters": json.dumps(parameters),
                "fold_roc_auc": fold_roc_auc,
            })

            # Save progress after each fold.
            pd.DataFrame(progress_rows).to_csv(
                model_result_dir / "cv_progress.csv",
                index=False,
            )

            print(
                f"Fold {fold_number}/{N_SPLITS} "
                f"ROC-AUC: {fold_roc_auc:.4f}"
            )

        mean_score = float(np.mean(fold_scores))
        std_score = float(np.std(fold_scores, ddof=1))

        candidate_rows.append({
            "candidate": candidate_number,
            "parameters": json.dumps(parameters),
            "mean_roc_auc": mean_score,
            "std_roc_auc": std_score,
        })

        pd.DataFrame(candidate_rows).to_csv(
            model_result_dir / "cv_results.csv",
            index=False,
        )

        print(
            f"Mean CV ROC-AUC: {mean_score:.4f} "
            f"+/- {std_score:.4f}"
        )

    # Select the candidate with the highest mean CV ROC-AUC.
    cv_results = pd.DataFrame(candidate_rows)

    cv_results = cv_results.sort_values(
        by=["mean_roc_auc", "std_roc_auc"],
        ascending=[False, True],
    ).reset_index(drop=True)

    cv_results.to_csv(
        model_result_dir / "cv_results.csv",
        index=False,
    )

    best_row = cv_results.iloc[0]
    best_parameters = json.loads(best_row["parameters"])

    print("\nBest CV parameters:")
    print(best_parameters)

    print(
        f"Best grouped CV ROC-AUC: "
        f"{best_row['mean_roc_auc']:.4f}"
    )

    with open(
        model_result_dir / "best_params.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "best_parameters": best_parameters,
                "mean_cv_roc_auc": float(best_row["mean_roc_auc"]),
                "std_cv_roc_auc": float(best_row["std_roc_auc"]),
            },
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # Fit the best candidate on the complete scaffold train set.
    # --------------------------------------------------------

    print("\nFitting selected model on scaffold training partition...")

    best_model = build_model(
        model_name,
        best_parameters,
    )

    best_model.fit(
        X_train,
        y_train,
    )

    model_path = MODEL_DIR / f"{model_name}_scaffold_tuned.joblib"

    joblib.dump(
        best_model,
        model_path,
    )

    # --------------------------------------------------------
    # Evaluate only on the scaffold validation partition.
    # --------------------------------------------------------

    print("Evaluating on scaffold validation partition...")

    validation_probabilities = best_model.predict_proba(
        X_validation
    )[:, 1]

    validation_predictions = (
        validation_probabilities >= 0.5
    ).astype(int)

    validation_metrics = calculate_metrics(
        y_validation,
        validation_probabilities,
    )

    validation_metrics["best_cv_roc_auc"] = float(
        best_row["mean_roc_auc"]
    )

    validation_metrics["cv_roc_auc_std"] = float(
        best_row["std_roc_auc"]
    )

    validation_metrics["best_parameters"] = best_parameters

    with open(
        model_result_dir / "validation_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            validation_metrics,
            file,
            indent=4,
        )

    validation_predictions_df = pd.DataFrame({
        "source_index": validation_data["source_index"],
        "scaffold_id": validation_data["scaffold_id"],
        "y_true": y_validation,
        "y_probability": validation_probabilities,
        "y_pred": validation_predictions,
    })

    validation_predictions_df.to_csv(
        model_result_dir / "validation_predictions.csv",
        index=False,
    )

    validation_confusion = confusion_matrix(
        y_validation,
        validation_predictions,
        labels=[0, 1],
    )

    pd.DataFrame(
        validation_confusion,
        index=["Actual_0", "Actual_1"],
        columns=["Predicted_0", "Predicted_1"],
    ).to_csv(
        model_result_dir / "validation_confusion_matrix.csv"
    )

    print("\nValidation metrics:")

    for metric, value in validation_metrics.items():
        if isinstance(value, (int, float, np.integer, np.floating)):
            print(f"{metric}: {value:.4f}")

    comparison_rows.append({
        "model": model_name,
        "best_cv_roc_auc": best_row["mean_roc_auc"],
        "cv_roc_auc_std": best_row["std_roc_auc"],
        **{
            key: value
            for key, value in validation_metrics.items()
            if key != "best_parameters"
        },
    })

    roc_plot_data.append(
        (model_name, y_validation, validation_probabilities)
    )

    pr_plot_data.append(
        (model_name, y_validation, validation_probabilities)
    )


# ============================================================
# 9. SAVE MODEL COMPARISON
# ============================================================

print("\n[4/7] Creating model comparison table...")

comparison_df = pd.DataFrame(comparison_rows)

comparison_df = comparison_df.sort_values(
    by="roc_auc",
    ascending=False,
).reset_index(drop=True)

comparison_df.to_csv(
    RESULT_DIR / "scaffold_validation_comparison.csv",
    index=False,
)

print("\nSCAFFOLD VALIDATION COMPARISON")
print(
    comparison_df[
        [
            "model",
            "best_cv_roc_auc",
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
# 10. ROC CURVE
# ============================================================

print("\n[5/7] Generating ROC curve...")

plt.figure(figsize=(8, 6))

for model_name, y_true, probabilities in roc_plot_data:

    RocCurveDisplay.from_predictions(
        y_true,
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

plt.title("Scaffold Validation ROC Curves")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "scaffold_validation_roc_curves.png",
    dpi=300,
)

plt.close()


# ============================================================
# 11. PRECISION-RECALL CURVE
# ============================================================

print("\n[6/7] Generating precision-recall curve...")

plt.figure(figsize=(8, 6))

for model_name, y_true, probabilities in pr_plot_data:

    PrecisionRecallDisplay.from_predictions(
        y_true,
        probabilities,
        name=model_name,
        ax=plt.gca(),
    )

plt.title("Scaffold Validation Precision-Recall Curves")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "scaffold_validation_precision_recall.png",
    dpi=300,
)

plt.close()


# ============================================================
# 12. FINAL REPORT
# ============================================================

print("\n[7/7] Saving final report...")

best_validation_model = comparison_df.iloc[0]["model"]

report_lines = [
    "SCAFFOLD-AWARE MODEL SELECTION REPORT",
    "=" * 55,
    "",
    f"Training compounds: {len(train_data)}",
    f"Validation compounds: {len(validation_data)}",
    f"CV folds: {N_SPLITS}",
    f"Features: {len(feature_columns)}",
    "",
    "Model ranking based on validation ROC-AUC:",
    "",
    comparison_df.to_string(index=False),
    "",
    f"Highest validation ROC-AUC: {best_validation_model}",
    "",
    "IMPORTANT:",
    "The scaffold test partition was not used in model tuning,",
    "model fitting, or validation comparison.",
]

report_text = "\n".join(report_lines)

with open(
    RESULT_DIR / "scaffold_model_selection_report.txt",
    "w",
    encoding="utf-8",
) as file:
    file.write(report_text)

print("\n" + report_text)

print("\n" + "=" * 65)
print("SCAFFOLD MODEL SELECTION COMPLETED")
print("=" * 65)

print(f"\nResults saved to: {RESULT_DIR}")
print(f"Models saved to: {MODEL_DIR}")