"""
Optimised scaffold-aware bootstrap analysis.

Resamples complete scaffolds with replacement and calculates
Cliff's delta using weighted Mann-Whitney statistics.

This avoids repeatedly constructing pandas DataFrames.
"""

from pathlib import Path

import numpy as np
import pandas as pd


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
    / "scaffold_bootstrap"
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

N_BOOTSTRAPS = 2000
RANDOM_STATE = 42

COMPARISONS = [
    {
        "name": "Actual non-inhibitors: FP vs TN",
        "actual_label": 0,
        "group_1": "FP",
        "group_2": "TN",
    },
    {
        "name": "Actual inhibitors: FN vs TP",
        "actual_label": 1,
        "group_1": "FN",
        "group_2": "TP",
    },
]


# ============================================================
# 2. WEIGHTED CLIFF'S DELTA
# ============================================================

def weighted_cliffs_delta(
    x,
    x_scaffold_indices,
    y_sorted,
    y_sorted_scaffold_indices,
    y_left_indices,
    y_right_indices,
    scaffold_weights,
):
    """
    Calculate weighted Cliff's delta.

    Scaffold weights represent how many times each scaffold
    was selected in a cluster-bootstrap replicate.

    Positive delta:
        Group x tends to have higher values than group y.

    Negative delta:
        Group x tends to have lower values than group y.
    """

    x_weights = scaffold_weights[x_scaffold_indices]

    sorted_y_weights = scaffold_weights[
        y_sorted_scaffold_indices
    ]

    n_x = x_weights.sum()
    n_y = sorted_y_weights.sum()

    if n_x == 0 or n_y == 0:
        return np.nan

    # Cumulative weights for sorted y observations.
    cumulative_weights = np.empty(
        len(sorted_y_weights) + 1,
        dtype=np.float64,
    )

    cumulative_weights[0] = 0

    np.cumsum(
        sorted_y_weights,
        out=cumulative_weights[1:],
    )

    # Weighted number of y observations smaller than each x.
    less_weight = cumulative_weights[y_left_indices]

    # Weighted number of tied y observations.
    equal_weight = (
        cumulative_weights[y_right_indices]
        - cumulative_weights[y_left_indices]
    )

    # U statistic: x > y plus half of ties.
    u_statistic = np.sum(
        x_weights * (
            less_weight + 0.5 * equal_weight
        )
    )

    return (2 * u_statistic / (n_x * n_y)) - 1


# ============================================================
# 3. LOAD DATA
# ============================================================

print("\n" + "=" * 65)
print("OPTIMISED SCAFFOLD-AWARE BOOTSTRAP ANALYSIS")
print("=" * 65)

print("\n[1/4] Loading error-analysis data...")

data = pd.read_csv(INPUT_PATH)

required_columns = [
    "scaffold_id",
    "y_true",
    "error_type",
    *DESCRIPTORS,
]

missing = [
    column
    for column in required_columns
    if column not in data.columns
]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

if data["scaffold_id"].isna().any():
    raise ValueError("Missing scaffold IDs detected.")

rng = np.random.default_rng(RANDOM_STATE)

results = []


# ============================================================
# 4. CLUSTER BOOTSTRAP
# ============================================================

for comparison in COMPARISONS:

    print("\n" + "-" * 65)
    print(comparison["name"])
    print("-" * 65)

    subset = data.loc[
        data["y_true"] == comparison["actual_label"]
    ].copy()

    subset["scaffold_id"] = (
        subset["scaffold_id"].astype(str)
    )

    group_1 = comparison["group_1"]
    group_2 = comparison["group_2"]

    group_1_data = subset.loc[
        subset["error_type"] == group_1
    ].copy()

    group_2_data = subset.loc[
        subset["error_type"] == group_2
    ].copy()

    scaffold_ids = pd.unique(
        subset["scaffold_id"]
    )

    n_scaffolds = len(scaffold_ids)

    scaffold_to_index = {
        scaffold: index
        for index, scaffold in enumerate(scaffold_ids)
    }

    x_scaffold_indices = (
        group_1_data["scaffold_id"]
        .map(scaffold_to_index)
        .to_numpy(dtype=np.int64)
    )

    y_scaffold_indices = (
        group_2_data["scaffold_id"]
        .map(scaffold_to_index)
        .to_numpy(dtype=np.int64)
    )

    print(f"Scaffolds: {n_scaffolds}")
    print(f"{group_1} compounds: {len(group_1_data)}")
    print(f"{group_2} compounds: {len(group_2_data)}")

    if len(group_1_data) < 2 or len(group_2_data) < 2:
        raise ValueError("Insufficient observations for comparison.")

    for descriptor in DESCRIPTORS:

        print(f"\nAnalyzing descriptor: {descriptor}")

        x = group_1_data[descriptor].to_numpy(
            dtype=np.float64
        )

        y = group_2_data[descriptor].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(
                f"Non-finite values found in {descriptor}."
            )

        # Sort y only once per descriptor.
        y_order = np.argsort(
            y,
            kind="mergesort",
        )

        y_sorted = y[y_order]

        y_sorted_scaffold_indices = (
            y_scaffold_indices[y_order]
        )

        # Find the positions of smaller and tied y values
        # for every x value. These remain unchanged across
        # bootstrap replicates.
        y_left_indices = np.searchsorted(
            y_sorted,
            x,
            side="left",
        )

        y_right_indices = np.searchsorted(
            y_sorted,
            x,
            side="right",
        )

        # Original, unweighted effect size.
        original_weights = np.ones(
            n_scaffolds,
            dtype=np.int64,
        )

        observed_delta = weighted_cliffs_delta(
            x,
            x_scaffold_indices,
            y_sorted,
            y_sorted_scaffold_indices,
            y_left_indices,
            y_right_indices,
            original_weights,
        )

        bootstrap_deltas = []

        # ----------------------------------------------------
        # Scaffold bootstrap
        # ----------------------------------------------------

        for iteration in range(1, N_BOOTSTRAPS + 1):

            # Sample whole scaffolds with replacement.
            sampled_scaffolds = rng.integers(
                low=0,
                high=n_scaffolds,
                size=n_scaffolds,
            )

            # Multiplicity of each scaffold.
            scaffold_weights = np.bincount(
                sampled_scaffolds,
                minlength=n_scaffolds,
            )

            delta = weighted_cliffs_delta(
                x,
                x_scaffold_indices,
                y_sorted,
                y_sorted_scaffold_indices,
                y_left_indices,
                y_right_indices,
                scaffold_weights,
            )

            if np.isfinite(delta):
                bootstrap_deltas.append(delta)

            # Visible progress.
            if iteration % 500 == 0:
                print(
                    f"  Bootstrap progress: "
                    f"{iteration}/{N_BOOTSTRAPS}"
                )

        bootstrap_deltas = np.asarray(
            bootstrap_deltas,
            dtype=np.float64,
        )

        if len(bootstrap_deltas) < 0.9 * N_BOOTSTRAPS:
            raise RuntimeError(
                f"Too many invalid replicates for {descriptor}: "
                f"{len(bootstrap_deltas)}/{N_BOOTSTRAPS}"
            )

        lower, upper = np.percentile(
            bootstrap_deltas,
            [2.5, 97.5],
        )

        results.append({
            "comparison": comparison["name"],
            "descriptor": descriptor,
            "n_group_1": len(x),
            "n_group_2": len(y),
            "n_scaffolds": n_scaffolds,
            "observed_cliffs_delta": observed_delta,
            "bootstrap_mean_delta": np.mean(bootstrap_deltas),
            "ci_95_lower": lower,
            "ci_95_upper": upper,
            "valid_bootstrap_replicates": len(
                bootstrap_deltas
            ),
            "ci_excludes_zero": (
                lower > 0 or upper < 0
            ),
        })

        print(
            f"Observed delta: {observed_delta:.4f}"
        )

        print(
            f"95% CI: ({lower:.4f}, {upper:.4f})"
        )


# ============================================================
# 5. SAVE RESULTS
# ============================================================

print("\n[3/4] Saving bootstrap results...")

results_df = pd.DataFrame(results)

results_path = (
    OUTPUT_DIR / "scaffold_bootstrap_cliffs_delta.csv"
)

results_df.to_csv(
    results_path,
    index=False,
)

# Save a readable report.
report_lines = [
    "SCAFFOLD-AWARE BOOTSTRAP ANALYSIS",
    "=" * 60,
    "",
    f"Bootstrap replicates: {N_BOOTSTRAPS}",
    f"Random seed: {RANDOM_STATE}",
    "",
    "Method:",
    "Complete scaffolds sampled with replacement.",
    "Cliff's delta calculated using scaffold multiplicity weights.",
    "95% percentile confidence intervals reported.",
    "",
    results_df.to_string(index=False),
    "",
    "Interpretation:",
    "A confidence interval entirely above zero indicates",
    "group 1 tends to have higher descriptor values.",
    "",
    "A confidence interval entirely below zero indicates",
    "group 1 tends to have lower descriptor values.",
    "",
    "An interval containing zero does not clearly establish",
    "a directional difference under this bootstrap procedure.",
    "",
    "These intervals quantify uncertainty under the chosen",
    "scaffold-resampling scheme. They do not establish causality.",
]

with open(
    OUTPUT_DIR / "scaffold_bootstrap_report.txt",
    "w",
    encoding="utf-8",
) as file:
    file.write("\n".join(report_lines))


# ============================================================
# 6. DISPLAY SUMMARY
# ============================================================

print("\n[4/4] Final results")

print(
    results_df[
        [
            "comparison",
            "descriptor",
            "observed_cliffs_delta",
            "ci_95_lower",
            "ci_95_upper",
            "ci_excludes_zero",
        ]
    ].round(4).to_string(index=False)
)

print("\n" + "=" * 65)
print("SCAFFOLD BOOTSTRAP COMPLETED")
print("=" * 65)

print(f"\nResults saved to: {OUTPUT_DIR}")