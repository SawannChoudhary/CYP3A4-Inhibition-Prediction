"""
Statistical analysis of molecular descriptor differences
between correctly and incorrectly classified compounds.

Comparisons:
1. False positives vs true negatives
   Among actual non-inhibitors.

2. False negatives vs true positives
   Among actual inhibitors.

Tests:
- Mann-Whitney U
- Cliff's delta
- Benjamini-Hochberg FDR correction
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import mannwhitneyu


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT / "results" / "error_analysis"
    / "all_test_predictions_with_errors.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "error_analysis"
    / "statistical_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DESCRIPTORS = [
    "molecular_weight",
    "logP",
    "TPSA",
    "HBD",
    "HBA",
    "rotatable_bonds",
    "aromatic_rings",
]

COMPARISONS = [
    {
        "name": "Actual non-inhibitors: FP vs TN",
        "group_1": "FP",
        "group_2": "TN",
    },
    {
        "name": "Actual inhibitors: FN vs TP",
        "group_1": "FN",
        "group_2": "TP",
    },
]


# ============================================================
# 2. BENJAMINI-HOCHBERG CORRECTION
# ============================================================

def benjamini_hochberg(p_values):
    """
    Apply Benjamini-Hochberg correction.

    Returns adjusted p-values in the original input order.
    """

    p_values = np.asarray(p_values, dtype=float)

    n = len(p_values)

    order = np.argsort(p_values)

    sorted_p = p_values[order]

    ranks = np.arange(1, n + 1)

    adjusted_sorted = sorted_p * n / ranks

    # Enforce monotonicity from largest to smallest p-value.
    adjusted_sorted = np.minimum.accumulate(
        adjusted_sorted[::-1]
    )[::-1]

    adjusted_sorted = np.clip(
        adjusted_sorted,
        0,
        1,
    )

    adjusted = np.empty(n)

    adjusted[order] = adjusted_sorted

    return adjusted


# ============================================================
# 3. CLIFF'S DELTA
# ============================================================

def calculate_cliffs_delta(x, y, mann_whitney_u):
    """
    Calculate Cliff's delta from the Mann-Whitney U statistic.

    Positive:
        Values in group x tend to be larger than group y.

    Negative:
        Values in group x tend to be smaller than group y.

    Near zero:
        Little separation between the distributions.
    """

    denominator = len(x) * len(y)

    if denominator == 0:
        return np.nan

    return (
        2 * mann_whitney_u / denominator
    ) - 1


# ============================================================
# 4. LOAD DATA
# ============================================================

print("\n" + "=" * 70)
print("STATISTICAL ERROR ANALYSIS")
print("=" * 70)

print("\n[1/4] Loading prediction and descriptor data...")

data = pd.read_csv(INPUT_PATH)

required_columns = [
    "error_type",
    *DESCRIPTORS,
]

missing = [
    column for column in required_columns
    if column not in data.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

print(f"Loaded compounds: {len(data)}")


# ============================================================
# 5. RUN STATISTICAL COMPARISONS
# ============================================================

print("\n[2/4] Running Mann-Whitney U tests...")

results = []

for comparison in COMPARISONS:

    group_1 = comparison["group_1"]
    group_2 = comparison["group_2"]

    print("\n" + "-" * 60)
    print(comparison["name"])
    print("-" * 60)

    subset_1 = data.loc[
        data["error_type"] == group_1
    ]

    subset_2 = data.loc[
        data["error_type"] == group_2
    ]

    print(f"{group_1}: {len(subset_1)} compounds")
    print(f"{group_2}: {len(subset_2)} compounds")

    for descriptor in DESCRIPTORS:

        x = subset_1[descriptor].dropna().to_numpy(
            dtype=float
        )

        y = subset_2[descriptor].dropna().to_numpy(
            dtype=float
        )

        if len(x) < 2 or len(y) < 2:
            continue

        test = mannwhitneyu(
            x,
            y,
            alternative="two-sided",
            method="auto",
        )

        delta = calculate_cliffs_delta(
            x,
            y,
            test.statistic,
        )

        median_difference = (
            np.median(x) - np.median(y)
        )

        mean_difference = (
            np.mean(x) - np.mean(y)
        )

        results.append({
            "comparison": comparison["name"],
            "group_1": group_1,
            "group_2": group_2,
            "descriptor": descriptor,
            "n_group_1": len(x),
            "n_group_2": len(y),
            "group_1_mean": np.mean(x),
            "group_2_mean": np.mean(y),
            "group_1_median": np.median(x),
            "group_2_median": np.median(y),
            "mean_difference_group1_minus_group2": mean_difference,
            "median_difference_group1_minus_group2": median_difference,
            "mannwhitney_u": test.statistic,
            "p_value": test.pvalue,
            "cliffs_delta": delta,
        })

        print(
            f"{descriptor}: "
            f"median difference={median_difference:.3f}, "
            f"Cliff's delta={delta:.3f}, "
            f"p={test.pvalue:.5g}"
        )


# ============================================================
# 6. MULTIPLE-TESTING CORRECTION
# ============================================================

print("\n[3/4] Applying Benjamini-Hochberg correction...")

results_df = pd.DataFrame(results)

if results_df.empty:
    raise ValueError("No statistical comparisons were generated.")

results_df["adjusted_p_value"] = (
    benjamini_hochberg(results_df["p_value"])
)

results_df["significant_fdr_0_05"] = (
    results_df["adjusted_p_value"] < 0.05
)

results_df["effect_direction"] = np.select(
    [
        results_df["cliffs_delta"] > 0,
        results_df["cliffs_delta"] < 0,
    ],
    [
        "Group 1 tends to be higher",
        "Group 1 tends to be lower",
    ],
    default="Little directional separation",
)

results_df = results_df.sort_values(
    ["comparison", "adjusted_p_value"]
).reset_index(drop=True)

results_df.to_csv(
    OUTPUT_DIR / "descriptor_statistical_tests.csv",
    index=False,
)


# ============================================================
# 7. SUMMARY
# ============================================================

print("\n[4/4] Saving summary...")

summary_lines = [
    "STATISTICAL ERROR ANALYSIS",
    "=" * 60,
    "",
    "Methodology:",
    "- Mann-Whitney U test, two-sided",
    "- Cliff's delta effect size",
    "- Benjamini-Hochberg FDR correction",
    "",
    "A descriptor is marked statistically significant",
    "when its adjusted p-value is below 0.05.",
    "",
    "Results:",
    "",
]

for comparison_name in results_df["comparison"].unique():

    summary_lines.append(comparison_name)
    summary_lines.append("-" * len(comparison_name))

    subset = results_df.loc[
        results_df["comparison"] == comparison_name
    ]

    for _, row in subset.iterrows():

        significance = (
            "FDR-significant"
            if row["significant_fdr_0_05"]
            else "Not FDR-significant"
        )

        summary_lines.append(
            f"{row['descriptor']}: "
            f"Cliff's delta={row['cliffs_delta']:.3f}, "
            f"adjusted p={row['adjusted_p_value']:.5g}, "
            f"{significance}"
        )

    summary_lines.append("")

summary_lines.extend([
    "INTERPRETATION CAUTION",
    "-" * 30,
    "Statistical association does not establish causation.",
    "Descriptor correlations and the small number of descriptor",
    "features limit mechanistic interpretation.",
    "These comparisons are exploratory and specific to this",
    "benchmark test set.",
])

summary = "\n".join(summary_lines)

with open(
    OUTPUT_DIR / "statistical_analysis_report.txt",
    "w",
    encoding="utf-8",
) as file:
    file.write(summary)

print("\n" + summary)

print("\n" + "=" * 70)
print("STATISTICAL ANALYSIS COMPLETED")
print("=" * 70)

print(f"\nResults saved to: {OUTPUT_DIR}")
