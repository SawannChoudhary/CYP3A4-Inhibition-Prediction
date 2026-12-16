
"""
Compound-Level SHAP Analysis
CYP3A4 Inhibition Prediction Project

Objectives:
1. Summarise SHAP contributions for selected features.
2. Compare SHAP contributions with actual fingerprint presence.
3. Retrieve molecular descriptors for individual compounds.
4. Investigate selected false positives and false negatives.
5. Identify the strongest positive and negative SHAP contributions.

Uses existing saved SHAP values. Does not retrain the model.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# =========================================================
# 1. PROJECT PATHS AND CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = ROOT / "data" / "raw" / "CYP3A4_Veith.csv"

FEATURE_FILE = (
    ROOT / "data" / "processed" / "molecular_features.csv"
)

SHAP_DIR = ROOT / "results" / "shap_analysis"

GLOBAL_SHAP_FILE = SHAP_DIR / "global_shap_values.csv"

LOCAL_SHAP_FILE = (
    SHAP_DIR / "local_error_case_shap_values.csv"
)

LOCAL_META_FILE = (
    SHAP_DIR / "local_error_case_metadata.csv"
)

OUTPUT_DIR = SHAP_DIR / "compound_level"

TARGET_BITS = [1603, 1536, 456]

TOP_N = 8

EXPECTED_SHAP_FEATURES = 2055


# =========================================================
# 2. HELPER FUNCTIONS
# =========================================================

def require_file(path):
    """Check whether an input file exists."""

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )


def get_shap_columns(df):
    """
    Identify the 2055 SHAP feature columns.

    Expected naming:
    descriptors__molecular_weight
    fingerprints__morgan_1603
    """

    columns = [
        col
        for col in df.columns
        if str(col).startswith(
            ("descriptors__", "fingerprints__")
        )
    ]

    if len(columns) != EXPECTED_SHAP_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_SHAP_FEATURES} SHAP features, "
            f"but found {len(columns)}."
        )

    return columns


def get_bit_column(bit_id):
    """Return the corresponding SHAP fingerprint column."""

    return f"fingerprints__morgan_{bit_id:04d}"


def get_matrix_feature_column(shap_column):
    """
    Convert a SHAP column name into its original
    molecular feature matrix column name.
    """

    if shap_column.startswith("descriptors__"):

        return shap_column.replace(
            "descriptors__",
            "",
            1
        )

    if shap_column.startswith("fingerprints__"):

        return shap_column.replace(
            "fingerprints__",
            "",
            1
        )

    raise ValueError(
        f"Unrecognised SHAP feature: {shap_column}"
    )


def validate_metadata(local_shap, local_meta):
    """
    Confirm that local SHAP metadata matches the
    independently saved local metadata file.
    """

    metadata_columns = [
        "source_index",
        "Y",
        "predicted_probability",
        "predicted_label",
        "error_type",
    ]

    for col in metadata_columns:

        if col not in local_shap.columns:
            raise ValueError(
                f"Missing metadata column in local SHAP: {col}"
            )

        if col not in local_meta.columns:
            raise ValueError(
                f"Missing metadata column in metadata file: {col}"
            )

    if local_shap["source_index"].duplicated().any():
        raise ValueError(
            "Duplicate source_index values in local SHAP file."
        )

    if local_meta["source_index"].duplicated().any():
        raise ValueError(
            "Duplicate source_index values in metadata file."
        )

    shap_meta = local_shap[
        metadata_columns
    ].copy()

    saved_meta = local_meta[
        metadata_columns
    ].copy()

    shap_meta = shap_meta.sort_values(
        "source_index"
    ).reset_index(drop=True)

    saved_meta = saved_meta.sort_values(
        "source_index"
    ).reset_index(drop=True)

    if not np.array_equal(
        shap_meta["source_index"].to_numpy(),
        saved_meta["source_index"].to_numpy()
    ):
        raise ValueError(
            "Local SHAP and metadata source indices differ."
        )

    for col in [
        "Y",
        "predicted_label",
        "error_type",
    ]:

        if not np.array_equal(
            shap_meta[col].to_numpy(),
            saved_meta[col].to_numpy()
        ):
            raise ValueError(
                f"Metadata mismatch in column: {col}"
            )

    probabilities_match = np.allclose(
        shap_meta["predicted_probability"].astype(float),
        saved_meta["predicted_probability"].astype(float),
        rtol=1e-9,
        atol=1e-10
    )

    if not probabilities_match:
        raise ValueError(
            "Predicted probabilities do not match."
        )

    print("Local SHAP metadata alignment: PASSED")


def validate_feature_mapping(shap_columns, features):
    """
    Verify that all SHAP feature names map to columns
    in the original molecular feature matrix.
    """

    mapping = {
        shap_col: get_matrix_feature_column(shap_col)
        for shap_col in shap_columns
    }

    missing = [
        matrix_col
        for matrix_col in mapping.values()
        if matrix_col not in features.columns
    ]

    if missing:
        raise ValueError(
            "Original feature matrix is missing columns: "
            f"{missing[:15]}"
        )

    return mapping


# =========================================================
# 3. LOAD AND VALIDATE INPUT FILES
# =========================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("COMPOUND-LEVEL SHAP ANALYSIS")
    print("=" * 65)

    input_files = [
        RAW_FILE,
        FEATURE_FILE,
        GLOBAL_SHAP_FILE,
        LOCAL_SHAP_FILE,
        LOCAL_META_FILE,
    ]

    for path in input_files:
        require_file(path)

    # Load datasets.

    raw = pd.read_csv(RAW_FILE)

    features = pd.read_csv(FEATURE_FILE)

    global_shap = pd.read_csv(GLOBAL_SHAP_FILE)

    local_shap = pd.read_csv(LOCAL_SHAP_FILE)

    local_meta = pd.read_csv(LOCAL_META_FILE)

    print("\nDATA DIMENSIONS")

    print("Raw dataset:", raw.shape)
    print("Feature matrix:", features.shape)
    print("Global SHAP:", global_shap.shape)
    print("Local SHAP:", local_shap.shape)
    print("Local metadata:", local_meta.shape)


    # =====================================================
    # 4. VERIFY ORIGINAL DATA ALIGNMENT
    # =====================================================

    print("\nVALIDATING DATA ALIGNMENT")

    required_raw_columns = {
        "SMILES",
        "Y",
    }

    required_feature_columns = {
        "source_index",
        "SMILES",
        "Y",
    }

    if not required_raw_columns.issubset(raw.columns):

        raise ValueError(
            f"Raw dataset missing columns: "
            f"{required_raw_columns - set(raw.columns)}"
        )

    if not required_feature_columns.issubset(
        features.columns
    ):

        raise ValueError(
            f"Feature matrix missing columns: "
            f"{required_feature_columns - set(features.columns)}"
        )

    if len(raw) != len(features):

        raise ValueError(
            "Raw dataset and feature matrix have different "
            "numbers of records."
        )

    if not np.array_equal(
        raw["SMILES"].astype(str).to_numpy(),
        features["SMILES"].astype(str).to_numpy()
    ):

        raise ValueError(
            "Raw SMILES and feature matrix SMILES are not aligned."
        )

    if not np.array_equal(
        raw["Y"].to_numpy(),
        features["Y"].to_numpy()
    ):

        raise ValueError(
            "Raw labels and feature matrix labels are not aligned."
        )

    print("SMILES alignment: PASSED")
    print("Label alignment: PASSED")


    # =====================================================
    # 5. VERIFY SOURCE INDEX
    # =====================================================

    if features["source_index"].duplicated().any():

        raise ValueError(
            "Duplicate source_index values in feature matrix."
        )

    expected_indices = np.arange(len(features))

    observed_indices = features[
        "source_index"
    ].to_numpy()

    if not np.array_equal(
        observed_indices,
        expected_indices
    ):

        raise ValueError(
            "Feature matrix source_index does not match "
            "original dataset row positions."
        )

    # Create lookup for fast compound retrieval.

    feature_lookup = features.set_index(
        "source_index",
        drop=False
    )

    print("Source index alignment: PASSED")


    # =====================================================
    # 6. IDENTIFY AND VALIDATE SHAP FEATURES
    # =====================================================

    shap_columns = get_shap_columns(global_shap)

    local_shap_columns = get_shap_columns(local_shap)

    if shap_columns != local_shap_columns:

        raise ValueError(
            "Global and local SHAP feature columns differ."
        )

    print(
        f"\nSHAP features identified: {len(shap_columns)}"
    )

    feature_mapping = validate_feature_mapping(
        shap_columns,
        features
    )

    print("SHAP-to-original-feature mapping: PASSED")

    validate_metadata(
        local_shap,
        local_meta
    )

    # Check numerical validity.

    global_values = global_shap[
        shap_columns
    ].apply(
        pd.to_numeric,
        errors="raise"
    )

    local_values = local_shap[
        shap_columns
    ].apply(
        pd.to_numeric,
        errors="raise"
    )

    if not np.isfinite(global_values.to_numpy()).all():

        raise ValueError(
            "Global SHAP data contains non-finite values."
        )

    if not np.isfinite(local_values.to_numpy()).all():

        raise ValueError(
            "Local SHAP data contains non-finite values."
        )


    # =====================================================
    # 7. GLOBAL SHAP ANALYSIS
    # =====================================================

    print("\n" + "=" * 65)
    print("GLOBAL SELECTED FEATURE ANALYSIS")
    print("=" * 65)

    selected_features = [
        "descriptors__logP",
        "descriptors__molecular_weight",
        "descriptors__aromatic_rings",
        "descriptors__rotatable_bonds",
        "descriptors__TPSA",
    ]

    selected_features.extend(
        [
            get_bit_column(bit)
            for bit in TARGET_BITS
        ]
    )

    summary_records = []

    for shap_column in selected_features:

        if shap_column not in global_values.columns:

            raise ValueError(
                f"Selected feature missing: {shap_column}"
            )

        values = global_values[
            shap_column
        ].astype(float)

        summary_records.append({

            "feature": shap_column,

            "original_feature_name": (
                feature_mapping[shap_column]
            ),

            "mean_absolute_shap": (
                values.abs().mean()
            ),

            "mean_signed_shap": (
                values.mean()
            ),

            "median_shap": (
                values.median()
            ),

            "positive_contribution_pct": (
                (values > 0).mean() * 100
            ),

            "negative_contribution_pct": (
                (values < 0).mean() * 100
            ),

            "zero_contribution_pct": (
                (values == 0).mean() * 100
            ),

            "minimum_shap": values.min(),

            "maximum_shap": values.max(),

        })

    global_summary = pd.DataFrame(
        summary_records
    )

    global_summary = global_summary.sort_values(
        "mean_absolute_shap",
        ascending=False
    )

    global_summary.to_csv(
        OUTPUT_DIR / "selected_feature_shap_summary.csv",
        index=False
    )

    print("\nSELECTED FEATURE SHAP SUMMARY")

    print(
        global_summary.round(5).to_string(index=False)
    )


    # =====================================================
    # 8. COMPOUND-LEVEL ERROR ANALYSIS
    # =====================================================

    print("\n" + "=" * 65)
    print("INDIVIDUAL ERROR CASE ANALYSIS")
    print("=" * 65)

    detail_records = []

    contribution_records = []

    descriptor_names = [
        "molecular_weight",
        "logP",
        "TPSA",
        "HBD",
        "HBA",
        "rotatable_bonds",
        "aromatic_rings",
    ]

    for _, row in local_shap.iterrows():

        source_index = int(
            row["source_index"]
        )

        if source_index not in feature_lookup.index:

            raise KeyError(
                f"Source index not found: {source_index}"
            )

        if not 0 <= source_index < len(raw):

            raise IndexError(
                f"Invalid original dataset index: {source_index}"
            )

        raw_row = raw.iloc[source_index]

        feature_row = feature_lookup.loc[
            source_index
        ]

        smiles = str(
            raw_row["SMILES"]
        )

        # Verify compound identity and label.

        if smiles != str(feature_row["SMILES"]):

            raise ValueError(
                f"SMILES mismatch for source index {source_index}"
            )

        actual_label = int(raw_row["Y"])

        if actual_label != int(row["Y"]):

            raise ValueError(
                f"Label mismatch for source index {source_index}"
            )

        if actual_label != int(feature_row["Y"]):

            raise ValueError(
                f"Feature matrix label mismatch for {source_index}"
            )

        error_type = str(
            row["error_type"]
        )

        record = {

            "source_index": source_index,

            "SMILES": smiles,

            "Y": actual_label,

            "predicted_label": int(
                row["predicted_label"]
            ),

            "predicted_probability": float(
                row["predicted_probability"]
            ),

            "error_type": error_type,

        }


        # -------------------------------------------------
        # 8A. MORGAN BIT PRESENCE AND SHAP CONTRIBUTION
        # -------------------------------------------------

        for bit_id in TARGET_BITS:

            shap_column = get_bit_column(
                bit_id
            )

            matrix_column = (
                f"morgan_{bit_id:04d}"
            )

            if matrix_column not in features.columns:

                raise ValueError(
                    f"Missing original fingerprint: {matrix_column}"
                )

            record[
                f"bit_{bit_id}_present"
            ] = int(
                feature_row[matrix_column]
            )

            record[
                f"bit_{bit_id}_shap"
            ] = float(
                row[shap_column]
            )


        # -------------------------------------------------
        # 8B. DESCRIPTOR VALUES AND SHAP CONTRIBUTIONS
        # -------------------------------------------------

        for name in descriptor_names:

            shap_column = (
                f"descriptors__{name}"
            )

            if name not in features.columns:

                raise ValueError(
                    f"Missing original descriptor: {name}"
                )

            record[
                f"{name}_value"
            ] = float(
                feature_row[name]
            )

            record[
                f"{name}_shap"
            ] = float(
                row[shap_column]
            )

        detail_records.append(
            record
        )


        # -------------------------------------------------
        # 8C. STRONGEST POSITIVE AND NEGATIVE CONTRIBUTIONS
        # -------------------------------------------------

        contributions = row[
            shap_columns
        ].astype(float)

        positive = contributions.nlargest(
            TOP_N
        )

        negative = contributions.nsmallest(
            TOP_N
        )

        for direction, selected in [

            ("positive", positive),

            ("negative", negative),

        ]:

            for shap_column, shap_value in selected.items():

                contribution_records.append({

                    "source_index": source_index,

                    "error_type": error_type,

                    "Y": actual_label,

                    "predicted_probability": float(
                        row["predicted_probability"]
                    ),

                    "direction": direction,

                    "feature": shap_column,

                    "original_feature_name": (
                        feature_mapping[shap_column]
                    ),

                    "shap_value": float(
                        shap_value
                    ),

                })


    # =====================================================
    # 9. SAVE COMPOUND REPORTS
    # =====================================================

    details_df = pd.DataFrame(
        detail_records
    )

    contributions_df = pd.DataFrame(
        contribution_records
    )

    details_df.to_csv(
        OUTPUT_DIR / "local_error_compound_details.csv",
        index=False
    )

    contributions_df.to_csv(
        OUTPUT_DIR / "local_error_top_contributions.csv",
        index=False
    )


    # =====================================================
    # 10. DISPLAY COMPACT RESULTS
    # =====================================================

    print("\n" + "=" * 65)
    print("LOCAL ERROR COMPOUND SUMMARY")
    print("=" * 65)

    display_columns = [

        "source_index",

        "error_type",

        "Y",

        "predicted_probability",

        "bit_456_present",

        "bit_456_shap",

        "bit_1536_present",

        "bit_1536_shap",

        "bit_1603_present",

        "bit_1603_shap",

    ]

    print(
        details_df[display_columns]
        .round(5)
        .to_string(index=False)
    )


    # =====================================================
    # 11. DISPLAY TOP CONTRIBUTIONS PER COMPOUND
    # =====================================================

    print("\n" + "=" * 65)
    print("TOP CONTRIBUTIONS BY ERROR CASE")
    print("=" * 65)

    for source_index in details_df["source_index"]:

        subset = contributions_df[
            contributions_df["source_index"]
            == source_index
        ]

        print(
            f"\nCompound source index: {source_index}"
        )

        for direction in [
            "positive",
            "negative",
        ]:

            print(
                f"\nTop {TOP_N} {direction} contributions:"
            )

            selected = subset[
                subset["direction"] == direction
            ][
                [
                    "feature",
                    "shap_value",
                ]
            ]

            print(
                selected
                .round(5)
                .to_string(index=False)
            )


    # =====================================================
    # 12. FINAL REPORT
    # =====================================================

    print("\n" + "=" * 65)
    print("ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print(f"\nCompounds analysed: {len(details_df)}")

    print(
        "Global SHAP compounds analysed:",
        len(global_shap)
    )

    print(
        "SHAP features analysed:",
        len(shap_columns)
    )

    print("\nOUTPUT DIRECTORY:")
    print(OUTPUT_DIR)

    print("\nGENERATED FILES:")

    print("- selected_feature_shap_summary.csv")

    print("- local_error_compound_details.csv")

    print("- local_error_top_contributions.csv")

    print(
        "\nNo model training or retraining was performed."
    )


# =========================================================
# 13. EXECUTION
# =========================================================

if __name__ == "__main__":
    main()
