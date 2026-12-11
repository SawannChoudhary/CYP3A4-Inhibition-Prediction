"""
XGBoost error analysis for CYP3A4 inhibition prediction.

Uses the previously generated scaffold test predictions.
Does not retrain or tune the model.

Analyses:
1. False positives and false negatives
2. Molecular descriptor distributions
3. Scaffold-level error rates
4. High-confidence prediction errors
5. RDKit molecular structure visualizations
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit.Chem import Draw


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

FEATURES_PATH = (
    ROOT / "data" / "processed" / "molecular_features.csv"
)

PREDICTIONS_PATH = (
    ROOT / "results" / "scaffold_evaluation"
    / "final_test" / "scaffold_test_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "error_analysis"
)

FIGURE_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 0.5
TOP_N = 20
MIN_SCAFFOLD_SIZE = 3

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
# 2. LOAD DATA
# ============================================================

print("\n" + "=" * 65)
print("XGBOOST ERROR ANALYSIS")
print("=" * 65)

print("\n[1/7] Loading test predictions and molecular features...")

predictions = pd.read_csv(PREDICTIONS_PATH)
features = pd.read_csv(FEATURES_PATH)

required_prediction_columns = [
    "source_index",
    "scaffold_id",
    "y_true",
    "XGBoost_probability",
    "XGBoost_prediction",
]

for column in required_prediction_columns:
    if column not in predictions.columns:
        raise ValueError(
            f"Missing prediction column: {column}"
        )

for column in [
    "source_index",
    "SMILES",
    "canonical_smiles",
    "Y",
    *DESCRIPTORS,
]:
    if column not in features.columns:
        raise ValueError(
            f"Missing feature column: {column}"
        )

if predictions["source_index"].duplicated().any():
    raise ValueError("Duplicate source_index in predictions.")

if features["source_index"].duplicated().any():
    raise ValueError("Duplicate source_index in feature matrix.")

data = predictions.merge(
    features[
        [
            "source_index",
            "SMILES",
            "canonical_smiles",
            "Y",
            *DESCRIPTORS,
        ]
    ],
    on="source_index",
    how="left",
    validate="one_to_one",
    indicator=True,
)

if not (data["_merge"] == "both").all():
    raise ValueError("Some predictions could not be matched to features.")

if not (data["y_true"] == data["Y"]).all():
    raise ValueError("Prediction labels do not match feature labels.")

data.drop(columns=["_merge"], inplace=True)

data["y_true"] = data["y_true"].astype(int)
data["XGBoost_prediction"] = data["XGBoost_prediction"].astype(int)
data["XGBoost_probability"] = pd.to_numeric(
    data["XGBoost_probability"],
    errors="raise",
)

if not data["XGBoost_probability"].between(0, 1).all():
    raise ValueError("Invalid probability values detected.")

if not np.isfinite(
    data[DESCRIPTORS].to_numpy(dtype=float)
).all():
    raise ValueError("Non-finite descriptor values detected.")

if not np.allclose(
    (data["XGBoost_probability"] >= THRESHOLD).astype(int),
    data["XGBoost_prediction"],
):
    raise ValueError("Saved predictions do not match the 0.5 threshold.")

print(f"Test compounds loaded: {len(data)}")


# ============================================================
# 3. IDENTIFY PREDICTION OUTCOMES
# ============================================================

print("\n[2/7] Classifying predictions...")

conditions = [
    (data["y_true"] == 0) & (data["XGBoost_prediction"] == 0),
    (data["y_true"] == 0) & (data["XGBoost_prediction"] == 1),
    (data["y_true"] == 1) & (data["XGBoost_prediction"] == 0),
    (data["y_true"] == 1) & (data["XGBoost_prediction"] == 1),
]

labels = [
    "TN",
    "FP",
    "FN",
    "TP",
]

data["error_type"] = np.select(
    conditions,
    labels,
    default="Unknown",
)

if (data["error_type"] == "Unknown").any():
    raise ValueError("Unexpected prediction outcome.")

data["is_error"] = data["error_type"].isin(
    ["FP", "FN"]
)

data["prediction_margin"] = abs(
    data["XGBoost_probability"] - THRESHOLD
)

data["error_confidence"] = np.where(
    data["error_type"] == "FP",
    data["XGBoost_probability"],
    np.where(
        data["error_type"] == "FN",
        1 - data["XGBoost_probability"],
        np.nan,
    ),
)

# Save all test predictions with error labels.
data.to_csv(
    OUTPUT_DIR / "all_test_predictions_with_errors.csv",
    index=False,
)

error_summary = (
    data["error_type"]
    .value_counts()
    .reindex(["TN", "FP", "FN", "TP"], fill_value=0)
    .rename_axis("error_type")
    .reset_index(name="count")
)

error_summary["percentage"] = (
    error_summary["count"] / len(data) * 100
)

error_summary.to_csv(
    OUTPUT_DIR / "error_type_summary.csv",
    index=False,
)

print("\nPrediction outcome summary:")
print(error_summary.to_string(index=False))


# ============================================================
# 4. SEPARATE FALSE POSITIVES AND FALSE NEGATIVES
# ============================================================

print("\n[3/7] Extracting incorrect predictions...")

false_positives = data.loc[
    data["error_type"] == "FP"
].copy()

false_negatives = data.loc[
    data["error_type"] == "FN"
].copy()

false_positives = false_positives.sort_values(
    "XGBoost_probability",
    ascending=False,
)

false_negatives = false_negatives.sort_values(
    "XGBoost_probability",
    ascending=True,
)

incorrect = data.loc[data["is_error"]].copy()

false_positives.to_csv(
    OUTPUT_DIR / "false_positives.csv",
    index=False,
)

false_negatives.to_csv(
    OUTPUT_DIR / "false_negatives.csv",
    index=False,
)

incorrect.to_csv(
    OUTPUT_DIR / "all_incorrect_predictions.csv",
    index=False,
)

# Most confident errors.
false_positives.head(TOP_N).to_csv(
    OUTPUT_DIR / "top_false_positives.csv",
    index=False,
)

false_negatives.head(TOP_N).to_csv(
    OUTPUT_DIR / "top_false_negatives.csv",
    index=False,
)

print(f"False positives: {len(false_positives)}")
print(f"False negatives: {len(false_negatives)}")
print(f"Total incorrect predictions: {len(incorrect)}")


# ============================================================
# 5. MOLECULAR DESCRIPTOR ANALYSIS
# ============================================================

print("\n[4/7] Comparing molecular descriptors...")

descriptor_rows = []

for error_type in ["TN", "FP", "FN", "TP"]:

    subset = data.loc[
        data["error_type"] == error_type
    ]

    for descriptor in DESCRIPTORS:

        values = subset[descriptor].dropna()

        descriptor_rows.append({
            "error_type": error_type,
            "descriptor": descriptor,
            "n": len(values),
            "mean": values.mean(),
            "median": values.median(),
            "std": values.std(),
        })

descriptor_summary = pd.DataFrame(descriptor_rows)

descriptor_summary.to_csv(
    OUTPUT_DIR / "descriptor_summary_by_outcome.csv",
    index=False,
)

# Conditional comparisons:
# FP versus TN among actual non-inhibitors.
# FN versus TP among actual inhibitors.

conditional_rows = []

comparisons = [
    ("Actual non-inhibitors", ["TN", "FP"]),
    ("Actual inhibitors", ["TP", "FN"]),
]

for comparison_name, error_types in comparisons:

    for error_type in error_types:

        subset = data.loc[
            data["error_type"] == error_type
        ]

        for descriptor in DESCRIPTORS:

            conditional_rows.append({
                "comparison": comparison_name,
                "prediction_outcome": error_type,
                "descriptor": descriptor,
                "n": len(subset),
                "mean": subset[descriptor].mean(),
                "median": subset[descriptor].median(),
            })

conditional_summary = pd.DataFrame(conditional_rows)

conditional_summary.to_csv(
    OUTPUT_DIR / "conditional_descriptor_comparison.csv",
    index=False,
)

# Create descriptor boxplots.
fig, axes = plt.subplots(
    2,
    4,
    figsize=(17, 9),
)

axes = axes.flatten()

for index, descriptor in enumerate(DESCRIPTORS):

    values = [
        data.loc[
            data["error_type"] == group,
            descriptor,
        ].dropna().to_numpy()
        for group in ["TN", "FP", "FN", "TP"]
    ]

    axes[index].boxplot(
        values,
        tick_labels=["TN", "FP", "FN", "TP"],
        showfliers=False,
    )

    axes[index].set_title(descriptor)
    axes[index].set_ylabel("Value")

axes[-1].axis("off")

fig.suptitle(
    "Molecular Descriptor Distributions by Prediction Outcome",
    fontsize=14,
)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "descriptor_distributions_by_outcome.png",
    dpi=300,
)

plt.close()


# ============================================================
# 6. SCAFFOLD-LEVEL ERROR ANALYSIS
# ============================================================

print("\n[5/7] Analysing errors by molecular scaffold...")

scaffold_summary = (
    data.groupby("scaffold_id")
    .agg(
        n_compounds=("source_index", "size"),
        actual_inhibitors=("y_true", "sum"),
        total_errors=("is_error", "sum"),
        false_positives=(
            "error_type",
            lambda x: (x == "FP").sum(),
        ),
        false_negatives=(
            "error_type",
            lambda x: (x == "FN").sum(),
        ),
    )
    .reset_index()
)

scaffold_summary["error_rate"] = (
    scaffold_summary["total_errors"]
    / scaffold_summary["n_compounds"]
)

scaffold_summary.to_csv(
    OUTPUT_DIR / "scaffold_error_summary.csv",
    index=False,
)

# Avoid over-interpreting scaffolds represented by very few compounds.
frequent_scaffolds = scaffold_summary.loc[
    scaffold_summary["n_compounds"] >= MIN_SCAFFOLD_SIZE
].copy()

frequent_scaffolds = frequent_scaffolds.sort_values(
    ["error_rate", "n_compounds"],
    ascending=[False, False],
)

frequent_scaffolds.to_csv(
    OUTPUT_DIR / "frequent_scaffold_errors.csv",
    index=False,
)

# Plot highest-error scaffolds, only when they meet the minimum size.
top_scaffolds = frequent_scaffolds.head(15).copy()

if not top_scaffolds.empty:

    plt.figure(figsize=(11, 7))

    plt.barh(
        top_scaffolds["scaffold_id"].astype(str).str[:25],
        top_scaffolds["error_rate"],
    )

    plt.xlabel("Error rate")
    plt.ylabel("Scaffold ID (truncated)")
    plt.title(
        f"Highest Error-Rate Scaffolds "
        f"(n >= {MIN_SCAFFOLD_SIZE})"
    )

    plt.gca().invert_yaxis()
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "highest_scaffold_error_rates.png",
        dpi=300,
    )

    plt.close()

print(f"Distinct test scaffolds: {len(scaffold_summary)}")
print(
    "Scaffolds meeting minimum size:",
    len(frequent_scaffolds),
)


# ============================================================
# 7. MOLECULAR STRUCTURE VISUALIZATION
# ============================================================

print("\n[6/7] Generating molecular structure grids...")

def create_structure_grid(
    table,
    output_path,
    title,
):

    selected = table.head(12).copy()

    molecules = []
    legends = []

    for _, row in selected.iterrows():

        molecule = Chem.MolFromSmiles(row["SMILES"])

        if molecule is None:
            continue

        molecules.append(molecule)

        legends.append(
            f"P(inhibitor)={row['XGBoost_probability']:.3f}"
            f"\nScaffold: {str(row['scaffold_id'])[:12]}"
        )

    if not molecules:
        print(f"No valid structures available for {title}.")
        return

    image = Draw.MolsToGridImage(
        molecules,
        molsPerRow=3,
        subImgSize=(350, 250),
        legends=legends,
    )

    image.save(output_path)

    print(f"Saved: {output_path}")


create_structure_grid(
    false_negatives,
    FIGURE_DIR / "top_false_negative_structures.png",
    "False Negatives",
)

create_structure_grid(
    false_positives,
    FIGURE_DIR / "top_false_positive_structures.png",
    "False Positives",
)


# ============================================================
# 8. FINAL SUMMARY
# ============================================================

print("\n[7/7] Saving analysis report...")

report = [
    "XGBOOST ERROR ANALYSIS REPORT",
    "=" * 55,
    "",
    f"Total test compounds: {len(data)}",
    f"True negatives: {(data['error_type'] == 'TN').sum()}",
    f"False positives: {len(false_positives)}",
    f"False negatives: {len(false_negatives)}",
    f"True positives: {(data['error_type'] == 'TP').sum()}",
    "",
    f"Total incorrect predictions: {len(incorrect)}",
    f"Overall error rate: {data['is_error'].mean():.4f}",
    "",
    f"Distinct scaffolds: {data['scaffold_id'].nunique()}",
    f"Scaffolds with at least {MIN_SCAFFOLD_SIZE} compounds: "
    f"{len(frequent_scaffolds)}",
    "",
    "Important interpretation:",
    "Descriptor distributions are descriptive comparisons.",
    "They do not establish that a descriptor causes prediction errors.",
    "",
    "False positives should be compared with true negatives",
    "among actual non-inhibitors.",
    "",
    "False negatives should be compared with true positives",
    "among actual inhibitors.",
    "",
    "No model fitting or threshold optimization was performed.",
]

report_text = "\n".join(report)

with open(
    OUTPUT_DIR / "error_analysis_report.txt",
    "w",
    encoding="utf-8",
) as file:
    file.write(report_text)

print("\n" + report_text)

print("\n" + "=" * 65)
print("XGBOOST ERROR ANALYSIS COMPLETED")
print("=" * 65)

print(f"\nResults saved to: {OUTPUT_DIR}")