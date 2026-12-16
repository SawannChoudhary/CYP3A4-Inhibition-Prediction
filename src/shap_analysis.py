
"""
SHAP Interpretation of CYP3A4 Inhibition Prediction

Selected model:
    Scaffold-trained XGBoost classifier

Analyses:
    1. Global feature importance
    2. SHAP beeswarm plot
    3. Molecular descriptor contributions
    4. Individual false-positive explanations
    5. Individual false-negative explanations

Methodology:
    Tree SHAP
    Interventional feature perturbation
    100-compound background from scaffold training data
    200-compound stratified explanation sample from scaffold test data
    Raw model output (log-odds)

No model training, tuning, or threshold optimisation is performed.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from scipy import sparse
from sklearn.model_selection import train_test_split


# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURES_PATH = (
    ROOT / "data" / "processed" / "molecular_features.csv"
)

SPLIT_PATH = (
    ROOT / "data" / "processed" / "splits" / "scaffold_split.csv"
)

MODEL_PATH = (
    ROOT / "models" / "XGBoost_scaffold_tuned.joblib"
)

REFERENCE_PREDICTIONS_PATH = (
    ROOT / "results" / "scaffold_evaluation"
    / "final_test" / "scaffold_test_predictions.csv"
)

OUTPUT_DIR = ROOT / "results" / "shap_analysis"

FIGURE_DIR = OUTPUT_DIR / "figures"

LOCAL_DIR = FIGURE_DIR / "individual_explanations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. ANALYSIS SETTINGS
# ============================================================

RANDOM_STATE = 42

BACKGROUND_SIZE = 100
EXPLANATION_SIZE = 200

TOP_LOCAL_ERRORS = 3

THRESHOLD = 0.5

DESCRIPTORS = [
    "molecular_weight",
    "logP",
    "TPSA",
    "HBD",
    "HBA",
    "rotatable_bonds",
    "aromatic_rings",
]


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def make_dense(matrix):
    """Convert sparse matrices to dense NumPy arrays."""

    if sparse.issparse(matrix):
        matrix = matrix.toarray()

    return np.asarray(matrix, dtype=np.float64)


def get_feature_rows(features, positions, feature_columns):
    """
    Retrieve selected feature rows without performing
    a large DataFrame merge.
    """

    selected = features.iloc[
        np.asarray(positions, dtype=np.int64)
    ][feature_columns]

    return selected.reset_index(drop=True)


def save_explanation_csv(
    metadata,
    shap_values,
    feature_names,
    output_path,
):
    """Save SHAP contributions with compound metadata."""

    required_columns = [
        "source_index",
        "scaffold_id",
        "Y",
        "predicted_probability",
        "predicted_label",
        "error_type",
    ]

    metadata_frame = (
        metadata[required_columns]
        .reset_index(drop=True)
        .copy()
    )

    shap_frame = pd.DataFrame(
        shap_values,
        columns=feature_names,
    )

    output = pd.concat(
        [metadata_frame, shap_frame],
        axis=1,
    )

    output.to_csv(output_path, index=False)


def classify_outcomes(actual, predicted):
    """
    Classify each observation as TN, FP, FN or TP.

    Explicit string default avoids NumPy dtype conflicts.
    """

    conditions = [
        (actual == 0) & (predicted == 0),
        (actual == 0) & (predicted == 1),
        (actual == 1) & (predicted == 0),
        (actual == 1) & (predicted == 1),
    ]

    return np.select(
        conditions,
        ["TN", "FP", "FN", "TP"],
        default="Unknown",
    )


# ============================================================
# 4. LOAD AND VALIDATE DATA
#    MEMORY-EFFICIENT IMPLEMENTATION
# ============================================================

print("\n" + "=" * 70)
print("SHAP INTERPRETATION: CYP3A4 XGBOOST MODEL")
print("=" * 70)

print("\n[1/9] Loading scaffold assignments and molecular features...")

for path in [FEATURES_PATH, SPLIT_PATH, MODEL_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

# ------------------------------------------------------------
# Load compact scaffold assignment table.
# ------------------------------------------------------------

splits = pd.read_csv(SPLIT_PATH)

required_split_columns = {
    "source_index",
    "scaffold_id",
    "split",
    "Y",
}

if not required_split_columns.issubset(splits.columns):
    raise ValueError(
        "Required columns are missing from scaffold_split.csv."
    )

splits["source_index"] = pd.to_numeric(
    splits["source_index"],
    errors="raise",
).astype(np.int64)

if splits["source_index"].duplicated().any():
    raise ValueError("Duplicate source_index in scaffold split.")

# ------------------------------------------------------------
# Inspect feature header without loading the full matrix.
# ------------------------------------------------------------

feature_header = pd.read_csv(
    FEATURES_PATH,
    nrows=0,
).columns.tolist()

fingerprint_columns = sorted(
    column
    for column in feature_header
    if column.startswith("morgan_")
)

if len(fingerprint_columns) != 2048:
    raise ValueError(
        f"Expected 2048 Morgan fingerprints, "
        f"found {len(fingerprint_columns)}."
    )

missing_descriptors = [
    column
    for column in DESCRIPTORS
    if column not in feature_header
]

if missing_descriptors:
    raise ValueError(
        f"Missing descriptors: {missing_descriptors}"
    )

if "source_index" not in feature_header or "Y" not in feature_header:
    raise ValueError(
        "source_index or Y missing from feature matrix."
    )

FEATURE_COLUMNS = DESCRIPTORS + fingerprint_columns

required_feature_columns = [
    "source_index",
    "Y",
    *FEATURE_COLUMNS,
]

# ------------------------------------------------------------
# Use compact numerical dtypes.
#
# Morgan fingerprints: uint8
# Integer descriptors: uint8
# Continuous descriptors: float32
# ------------------------------------------------------------

dtype_map = {
    "source_index": np.int64,
    "Y": np.int8,
    "molecular_weight": np.float32,
    "logP": np.float32,
    "TPSA": np.float32,
    "HBD": np.uint8,
    "HBA": np.uint8,
    "rotatable_bonds": np.uint8,
    "aromatic_rings": np.uint8,
}

for column in fingerprint_columns:
    dtype_map[column] = np.uint8

print("Reading molecular feature matrix...")

features = pd.read_csv(
    FEATURES_PATH,
    usecols=required_feature_columns,
    dtype=dtype_map,
)

if features["source_index"].duplicated().any():
    raise ValueError("Duplicate source_index in feature matrix.")

# ------------------------------------------------------------
# Match feature rows using source_index positions.
# Avoid a large pandas merge.
# ------------------------------------------------------------

feature_index = pd.Index(features["source_index"])

feature_positions = feature_index.get_indexer(
    splits["source_index"]
)

if (feature_positions < 0).any():
    raise ValueError(
        f"{int((feature_positions < 0).sum())} "
        "scaffold records have no matching feature row."
    )

feature_labels = features["Y"].to_numpy()[feature_positions]

split_labels = splits["Y"].to_numpy()

if not np.array_equal(feature_labels, split_labels):
    raise ValueError(
        "Label mismatch between scaffold split and feature matrix."
    )

# Compact metadata only.
data = splits[
    ["source_index", "scaffold_id", "split", "Y"]
].copy()

data["_feature_position"] = feature_positions

del feature_index
del feature_positions

# ------------------------------------------------------------
# Separate train, validation and test.
# ------------------------------------------------------------

train_data = (
    data.loc[data["split"] == "train"]
    .reset_index(drop=True)
)

validation_data = (
    data.loc[data["split"] == "validation"]
    .reset_index(drop=True)
)

test_data = (
    data.loc[data["split"] == "test"]
    .reset_index(drop=True)
)

print(f"Total compounds: {len(data)}")
print(f"Total molecular features: {len(FEATURE_COLUMNS)}")
print(f"Molecular descriptors: {len(DESCRIPTORS)}")
print(f"Morgan fingerprints: {len(fingerprint_columns)}")

print(f"\nTraining compounds: {len(train_data)}")
print(f"Validation compounds: {len(validation_data)}")
print(f"Test compounds: {len(test_data)}")

# ------------------------------------------------------------
# Verify scaffold separation.
# ------------------------------------------------------------

train_scaffolds = set(train_data["scaffold_id"])
validation_scaffolds = set(validation_data["scaffold_id"])
test_scaffolds = set(test_data["scaffold_id"])

if train_scaffolds & validation_scaffolds:
    raise ValueError("Training-validation scaffold overlap.")

if train_scaffolds & test_scaffolds:
    raise ValueError("Training-test scaffold overlap.")

if validation_scaffolds & test_scaffolds:
    raise ValueError("Validation-test scaffold overlap.")

print("Scaffold separation verified.")

# ------------------------------------------------------------
# Load trained model.
# ------------------------------------------------------------

print("\nLoading saved scaffold-trained XGBoost model...")

model = joblib.load(MODEL_PATH)

if not hasattr(model, "named_steps"):
    raise ValueError("Expected a fitted sklearn Pipeline.")

if "preprocessing" not in model.named_steps:
    raise ValueError("Missing preprocessing step in pipeline.")

if "classifier" not in model.named_steps:
    raise ValueError("Missing classifier step in pipeline.")

preprocessor = model.named_steps["preprocessing"]
classifier = model.named_steps["classifier"]

feature_names = [
    str(name)
    for name in preprocessor.get_feature_names_out()
]

if len(feature_names) != len(FEATURE_COLUMNS):
    raise ValueError(
        "Transformed feature count does not match input feature count."
    )

print("Saved model loaded successfully.")
print(f"Number of transformed features: {len(feature_names)}")


# ============================================================
# 5. VERIFY SAVED TEST PREDICTIONS
# ============================================================

print("\n[2/9] Verifying model predictions against saved test results...")

if not REFERENCE_PREDICTIONS_PATH.exists():
    raise FileNotFoundError(
        f"Reference predictions not found: "
        f"{REFERENCE_PREDICTIONS_PATH}"
    )

reference = pd.read_csv(REFERENCE_PREDICTIONS_PATH)

reference_columns = [
    "source_index",
    "XGBoost_probability",
    "XGBoost_prediction",
]

if not set(reference_columns).issubset(reference.columns):
    raise ValueError("Required reference prediction columns are missing.")

if reference["source_index"].duplicated().any():
    raise ValueError("Duplicate source_index in reference predictions.")

# Retrieve only test-compound feature rows.
test_feature_frame = get_feature_rows(
    features,
    test_data["_feature_position"].to_numpy(),
    FEATURE_COLUMNS,
)

# Recalculate predictions with the saved pipeline.
test_probabilities = model.predict_proba(
    test_feature_frame
)[:, 1]

test_predictions = (
    test_probabilities >= THRESHOLD
).astype(int)

verification = pd.DataFrame({
    "source_index": test_data["source_index"].to_numpy(),
    "calculated_probability": test_probabilities,
    "calculated_prediction": test_predictions,
})

verification = verification.merge(
    reference[reference_columns],
    on="source_index",
    how="left",
    validate="one_to_one",
    indicator=True,
)

if not (verification["_merge"] == "both").all():
    raise ValueError(
        "Some test compounds are missing from reference predictions."
    )

probability_difference = float(
    np.max(
        np.abs(
            verification["calculated_probability"].to_numpy()
            - verification["XGBoost_probability"].to_numpy()
        )
    )
)

prediction_match = np.array_equal(
    verification["calculated_prediction"].to_numpy(),
    verification["XGBoost_prediction"].to_numpy(),
)

print(
    f"Maximum probability difference: "
    f"{probability_difference:.12f}"
)

print(f"Binary predictions match: {prediction_match}")

if probability_difference > 1e-6 or not prediction_match:
    raise ValueError(
        "Saved model does not reproduce original predictions. "
        "SHAP analysis stopped."
    )

print("Model prediction verification passed.")


# ============================================================
# 6. PREPARE BACKGROUND AND EXPLANATION DATA
# ============================================================

print("\n[3/9] Preparing SHAP background and explanation samples...")

if len(train_data) < BACKGROUND_SIZE:
    raise ValueError("Insufficient training compounds.")

if len(test_data) < EXPLANATION_SIZE:
    raise ValueError("Insufficient test compounds.")

# Background: training compounds only.
background_data = train_data.sample(
    n=BACKGROUND_SIZE,
    random_state=RANDOM_STATE,
).copy()

background_feature_frame = get_feature_rows(
    features,
    background_data["_feature_position"].to_numpy(),
    FEATURE_COLUMNS,
)

background_matrix = make_dense(
    preprocessor.transform(background_feature_frame)
)

# Explanation sample: stratified sample from scaffold test set.
global_data, _ = train_test_split(
    test_data,
    train_size=EXPLANATION_SIZE,
    stratify=test_data["Y"],
    random_state=RANDOM_STATE,
)

global_data = global_data.copy().reset_index(drop=True)

global_feature_frame = get_feature_rows(
    features,
    global_data["_feature_position"].to_numpy(),
    FEATURE_COLUMNS,
)

global_matrix = make_dense(
    preprocessor.transform(global_feature_frame)
)

global_data["predicted_probability"] = model.predict_proba(
    global_feature_frame
)[:, 1]

global_data["predicted_label"] = (
    global_data["predicted_probability"] >= THRESHOLD
).astype(int)

# Explicit string default fixes NumPy 2.x dtype compatibility.
global_data["error_type"] = classify_outcomes(
    global_data["Y"].to_numpy(),
    global_data["predicted_label"].to_numpy(),
)

if (global_data["error_type"] == "Unknown").any():
    raise ValueError("Unexpected classification outcome in explanation sample.")

print(f"Background compounds: {len(background_data)}")
print(f"Global explanation compounds: {len(global_data)}")

print("\nExplanation sample class distribution:")
print(global_data["Y"].value_counts().sort_index())


# ============================================================
# 7. INITIALISE TREE SHAP
# ============================================================

print("\n[4/9] Initialising TreeExplainer...")

explainer = shap.TreeExplainer(
    classifier,
    data=background_matrix,
    feature_perturbation="interventional",
    model_output="raw",
    feature_names=feature_names,
)

print("TreeExplainer initialised successfully.")
print("Feature perturbation: interventional")
print("Output being explained: raw XGBoost margin (log-odds)")


# ============================================================
# 8. CALCULATE GLOBAL SHAP VALUES
# ============================================================

print("\n[5/9] Calculating global SHAP values...")

shap_values = explainer.shap_values(
    global_matrix,
    check_additivity=False,
)

shap_values = np.asarray(shap_values)

# Handle possible singleton output dimension.
if shap_values.ndim == 3 and shap_values.shape[-1] == 1:
    shap_values = shap_values[:, :, 0]

if shap_values.ndim != 2:
    raise ValueError(
        f"Unexpected SHAP shape: {shap_values.shape}. "
        "Expected (samples, features)."
    )

if shap_values.shape != global_matrix.shape:
    raise ValueError(
        f"SHAP output shape {shap_values.shape} does not match "
        f"input shape {global_matrix.shape}."
    )

if not np.isfinite(shap_values).all():
    raise ValueError("Non-finite SHAP values detected.")

expected_value = float(
    np.asarray(explainer.expected_value).reshape(-1)[0]
)

# ------------------------------------------------------------
# Independent additivity check:
# Base value + sum of SHAP values = raw model output.
# ------------------------------------------------------------

raw_margin = classifier.predict(
    global_matrix,
    output_margin=True,
)

reconstructed_margin = (
    expected_value + shap_values.sum(axis=1)
)

additivity_errors = np.abs(
    reconstructed_margin - raw_margin
)

max_additivity_error = float(
    np.max(additivity_errors)
)

mean_additivity_error = float(
    np.mean(additivity_errors)
)

print(f"Expected value: {expected_value:.8f}")

print(
    f"Maximum additivity error: {max_additivity_error:.10f}"
)

print(
    f"Mean additivity error: {mean_additivity_error:.10f}"
)

if max_additivity_error > 1e-4:
    raise ValueError(
        "SHAP additivity check failed. "
        "Do not interpret the results until resolved."
    )

print("SHAP additivity verification passed.")

global_explanation = shap.Explanation(
    values=shap_values,
    base_values=np.full(len(global_data), expected_value),
    data=global_matrix,
    feature_names=feature_names,
)

save_explanation_csv(
    global_data,
    shap_values,
    feature_names,
    OUTPUT_DIR / "global_shap_values.csv",
)


# ============================================================
# 9. GLOBAL FEATURE IMPORTANCE
# ============================================================

print("\n[6/9] Calculating global feature importance...")

importance = pd.DataFrame({
    "feature": feature_names,

    "mean_absolute_shap": np.mean(
        np.abs(shap_values),
        axis=0,
    ),

    "mean_signed_shap": np.mean(
        shap_values,
        axis=0,
    ),
})

importance["feature_type"] = np.where(
    importance["feature"].str.startswith("descriptors__"),
    "Molecular descriptor",
    "Morgan fingerprint",
)

importance = importance.sort_values(
    "mean_absolute_shap",
    ascending=False,
).reset_index(drop=True)

importance.insert(
    0,
    "rank",
    np.arange(1, len(importance) + 1),
)

importance.to_csv(
    OUTPUT_DIR / "global_feature_importance.csv",
    index=False,
)

print("\nTOP 20 GLOBALLY IMPORTANT FEATURES")

print(
    importance[
        [
            "rank",
            "feature",
            "feature_type",
            "mean_absolute_shap",
        ]
    ].head(20).to_string(index=False)
)

# ------------------------------------------------------------
# Molecular descriptor importance.
# ------------------------------------------------------------

descriptor_importance = importance.loc[
    importance["feature_type"] == "Molecular descriptor"
].copy()

descriptor_importance = descriptor_importance.sort_values(
    "mean_absolute_shap",
    ascending=False,
).reset_index(drop=True)

if len(descriptor_importance) != len(DESCRIPTORS):
    raise ValueError(
        "Could not identify all seven molecular descriptors."
    )

descriptor_importance.to_csv(
    OUTPUT_DIR / "descriptor_shap_importance.csv",
    index=False,
)

print("\nMOLECULAR DESCRIPTOR IMPORTANCE")

print(
    descriptor_importance[
        [
            "feature",
            "mean_absolute_shap",
            "mean_signed_shap",
        ]
    ].to_string(index=False)
)


# ============================================================
# 10. GLOBAL SHAP VISUALISATIONS
# ============================================================

print("\n[7/9] Generating global SHAP visualisations...")

# ------------------------------------------------------------
# 10A. Beeswarm plot.
# ------------------------------------------------------------

shap.plots.beeswarm(
    global_explanation,
    max_display=20,
    show=False,
)

plt.gcf().set_size_inches(11, 8)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "shap_summary_beeswarm_top20.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close("all")

# ------------------------------------------------------------
# 10B. Global importance bar plot.
# ------------------------------------------------------------

shap.plots.bar(
    global_explanation,
    max_display=25,
    show=False,
)

plt.gcf().set_size_inches(10, 8)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "shap_global_importance_top25.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close("all")

# ------------------------------------------------------------
# 10C. Descriptor importance plot.
# ------------------------------------------------------------

descriptor_plot = descriptor_importance.sort_values(
    "mean_absolute_shap",
    ascending=True,
).copy()

descriptor_plot["clean_feature_name"] = (
    descriptor_plot["feature"].str.replace(
        "descriptors__",
        "",
        regex=False,
    )
)

plt.figure(figsize=(9, 5))

plt.barh(
    descriptor_plot["clean_feature_name"],
    descriptor_plot["mean_absolute_shap"],
)

plt.xlabel("Mean absolute SHAP value (raw margin)")
plt.ylabel("Molecular descriptor")

plt.title(
    "Global SHAP Importance of Molecular Descriptors"
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "shap_descriptor_importance.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close()


# ============================================================
# 11. INDIVIDUAL ERROR EXPLANATIONS
# ============================================================

print("\n[8/9] Generating individual prediction explanations...")

test_data = test_data.copy()

test_data["predicted_probability"] = test_probabilities

test_data["predicted_label"] = test_predictions

# Explicit string default prevents NumPy dtype conflicts.
test_data["error_type"] = classify_outcomes(
    test_data["Y"].to_numpy(),
    test_data["predicted_label"].to_numpy(),
)

if (test_data["error_type"] == "Unknown").any():
    raise ValueError("Unexpected classification outcomes in test data.")

# ------------------------------------------------------------
# Select most confident false positives and false negatives.
# ------------------------------------------------------------

false_positives = (
    test_data.loc[test_data["error_type"] == "FP"]
    .sort_values(
        "predicted_probability",
        ascending=False,
    )
    .head(TOP_LOCAL_ERRORS)
)

false_negatives = (
    test_data.loc[test_data["error_type"] == "FN"]
    .sort_values(
        "predicted_probability",
        ascending=True,
    )
    .head(TOP_LOCAL_ERRORS)
)

if len(false_positives) != TOP_LOCAL_ERRORS:
    raise ValueError("Insufficient false-positive cases.")

if len(false_negatives) != TOP_LOCAL_ERRORS:
    raise ValueError("Insufficient false-negative cases.")

local_data = pd.concat(
    [
        false_positives,
        false_negatives,
    ],
    ignore_index=True,
)

local_feature_frame = get_feature_rows(
    features,
    local_data["_feature_position"].to_numpy(),
    FEATURE_COLUMNS,
)

local_matrix = make_dense(
    preprocessor.transform(local_feature_frame)
)

local_shap_values = np.asarray(
    explainer.shap_values(
        local_matrix,
        check_additivity=False,
    )
)

if local_shap_values.ndim == 3 and local_shap_values.shape[-1] == 1:
    local_shap_values = local_shap_values[:, :, 0]

if local_shap_values.shape != local_matrix.shape:
    raise ValueError("Unexpected local SHAP output dimensions.")

if not np.isfinite(local_shap_values).all():
    raise ValueError("Non-finite local SHAP values detected.")

local_explanation = shap.Explanation(
    values=local_shap_values,
    base_values=np.full(len(local_data), expected_value),
    data=local_matrix,
    feature_names=feature_names,
)

# ------------------------------------------------------------
# Save metadata and local SHAP values.
# ------------------------------------------------------------

local_metadata = local_data[
    [
        "source_index",
        "scaffold_id",
        "Y",
        "predicted_probability",
        "predicted_label",
        "error_type",
    ]
].copy()

local_metadata.to_csv(
    OUTPUT_DIR / "local_error_case_metadata.csv",
    index=False,
)

save_explanation_csv(
    local_data,
    local_shap_values,
    feature_names,
    OUTPUT_DIR / "local_error_case_shap_values.csv",
)

# ------------------------------------------------------------
# Generate waterfall plots for all six error cases.
# ------------------------------------------------------------

for index, row in local_metadata.reset_index(drop=True).iterrows():

    case_name = (
        f"{row['error_type']}_{row['source_index']}"
    )

    shap.plots.waterfall(
        local_explanation[index],
        max_display=15,
        show=False,
    )

    plt.title(
        f"{row['error_type']} | "
        f"Source index: {row['source_index']} | "
        f"P(inhibitor): "
        f"{row['predicted_probability']:.3f}"
    )

    plt.tight_layout()

    plt.savefig(
        LOCAL_DIR / f"{case_name}_waterfall.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close("all")

print(f"Individual explanations generated: {len(local_data)}")


# ============================================================
# 12. SAVE FINAL SHAP REPORT
# ============================================================

print("\n[9/9] Saving SHAP analysis report...")

report_lines = [
    "SHAP INTERPRETATION REPORT",
    "=" * 65,
    "",
    "MODEL",
    "Scaffold-trained XGBoost classifier",
    "",
    "SOFTWARE",
    f"SHAP version: {shap.__version__}",
    "",
    "EXPLANATION CONFIGURATION",
    f"Background compounds: {BACKGROUND_SIZE}",
    f"Global explanation compounds: {EXPLANATION_SIZE}",
    f"Individual error cases: {len(local_data)}",
    f"Total features: {len(feature_names)}",
    "Feature perturbation: interventional",
    "Model output: raw margin (log-odds)",
    "",
    "PREDICTION VERIFICATION",
    f"Maximum probability difference: {probability_difference:.12f}",
    f"Binary predictions match: {prediction_match}",
    "",
    "SHAP ADDITIVITY VERIFICATION",
    f"Expected value: {expected_value:.8f}",
    f"Maximum additivity error: {max_additivity_error:.10f}",
    f"Mean additivity error: {mean_additivity_error:.10f}",
    "",
    "TOP 20 GLOBALLY IMPORTANT FEATURES",
    importance.head(20).to_string(index=False),
    "",
    "MOLECULAR DESCRIPTOR IMPORTANCE",
    descriptor_importance.to_string(index=False),
    "",
    "INTERPRETATION LIMITATIONS",
    "- SHAP explains the behaviour of the fitted model.",
    "- SHAP does not establish biological causality.",
    "- Morgan fingerprint bits are hashed structural features.",
    "- Individual fingerprint bits require further structural",
    "  interpretation before assigning chemical meaning.",
    "- Global SHAP analysis uses a sample of scaffold-test compounds.",
    "- This analysis does not constitute external validation.",
    "- No model fitting or hyperparameter tuning was performed.",
]

with open(
    OUTPUT_DIR / "shap_analysis_report.txt",
    "w",
    encoding="utf-8",
) as file:
    file.write("\n".join(report_lines))


# ============================================================
# 13. COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("SHAP ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nImportant outputs:")

print(
    OUTPUT_DIR / "global_feature_importance.csv"
)

print(
    OUTPUT_DIR / "descriptor_shap_importance.csv"
)

print(
    FIGURE_DIR / "shap_summary_beeswarm_top20.png"
)

print(
    FIGURE_DIR / "shap_global_importance_top25.png"
)

print(
    FIGURE_DIR / "shap_descriptor_importance.png"
)

print(
    LOCAL_DIR
)

print(
    OUTPUT_DIR / "shap_analysis_report.txt"
)

print("\nResults directory:")
print(OUTPUT_DIR)
