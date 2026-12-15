
"""
Applicability Domain Assessment
CYP3A4 Inhibition Prediction Project

Method:
- RDKit Morgan fingerprints
- Radius 2, 2048 bits, chirality enabled
- Tanimoto similarity
- Training compounds used as the reference chemical space
- Training nearest-neighbour similarity calculated leave-one-out
- Operational threshold derived from the 5th percentile
  of training leave-one-out similarities

Validation and test compounds are queries only.
They are never added to the reference set.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator


# =========================================================
# 1. PROJECT PATHS AND CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = (
    ROOT / "data" / "raw" / "CYP3A4_Veith.csv"
)

SPLIT_FILE = (
    ROOT / "data" / "processed" / "splits"
    / "scaffold_split.csv"
)

TEST_PREDICTIONS_FILE = (
    ROOT / "results" / "scaffold_evaluation"
    / "final_test" / "scaffold_test_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "applicability_domain"
)

FP_RADIUS = 2
FP_SIZE = 2048
USE_CHIRALITY = True

THRESHOLD_QUANTILE = 0.05

PROGRESS_INTERVAL = 250

EXPECTED_SPLIT_COUNTS = {
    "train": 8555,
    "validation": 1832,
    "test": 1941,
}


# =========================================================
# 2. INITIALIZE MORGAN GENERATOR
# =========================================================

FINGERPRINT_GENERATOR = (
    rdFingerprintGenerator.GetMorganGenerator(
        radius=FP_RADIUS,
        fpSize=FP_SIZE,
        includeChirality=USE_CHIRALITY,
        useBondTypes=True,
    )
)


# =========================================================
# 3. MOLECULAR FINGERPRINT FUNCTION
# =========================================================

def generate_fingerprint(smiles, source_index):
    """
    Convert SMILES into an RDKit Morgan fingerprint.

    Raises an informative error if the molecular structure
    cannot be parsed.
    """

    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None:
        raise ValueError(
            f"Invalid SMILES at source_index {source_index}: "
            f"{smiles}"
        )

    return FINGERPRINT_GENERATOR.GetFingerprint(
        molecule
    )


# =========================================================
# 4. CALCULATE NEAREST TRAINING NEIGHBOUR
# =========================================================

def calculate_nearest_similarity(
    query_indices,
    reference_indices,
    fingerprint_lookup,
    reference_fingerprints,
    exclude_self=False,
    description="",
):
    """
    Find each query compound's most similar training compound.

    For training compounds, exclude the query itself.
    For validation and test compounds, compare against the
    complete training reference set.
    """

    records = []

    total = len(query_indices)

    for position, source_index in enumerate(
        query_indices,
        start=1
    ):

        query_fingerprint = fingerprint_lookup[
            source_index
        ]

        similarities = np.asarray(
            DataStructs.BulkTanimotoSimilarity(
                query_fingerprint,
                reference_fingerprints
            ),
            dtype=np.float64
        )

        # Exclude the compound itself during training LOO.
        if exclude_self:

            similarities[position - 1] = -1.0

        nearest_position = int(
            np.argmax(similarities)
        )

        nearest_similarity = float(
            similarities[nearest_position]
        )

        if nearest_similarity < 0:
            raise RuntimeError(
                f"No valid reference neighbour for "
                f"source_index {source_index}"
            )

        nearest_source_index = int(
            reference_indices[nearest_position]
        )

        records.append({

            "source_index": int(source_index),

            "nearest_training_source_index": (
                nearest_source_index
            ),

            "max_tanimoto_to_training": (
                nearest_similarity
            ),

        })

        if position % PROGRESS_INTERVAL == 0 or position == total:

            print(
                f"{description}: "
                f"{position:,}/{total:,}"
            )

    return records


# =========================================================
# 5. LOAD AND VALIDATE DATA
# =========================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("CYP3A4 APPLICABILITY DOMAIN ASSESSMENT")
    print("=" * 70)

    for path in [
        RAW_FILE,
        SPLIT_FILE,
        TEST_PREDICTIONS_FILE,
    ]:

        if not path.exists():
            raise FileNotFoundError(path)

    raw = pd.read_csv(RAW_FILE)

    split_df = pd.read_csv(SPLIT_FILE)

    test_predictions = pd.read_csv(
        TEST_PREDICTIONS_FILE
    )

    print("\nINPUT DIMENSIONS")
    print("Raw dataset:", raw.shape)
    print("Scaffold split:", split_df.shape)
    print("Test predictions:", test_predictions.shape)

    required_raw = {
        "SMILES",
        "Y",
    }

    required_split = {
        "source_index",
        "scaffold_id",
        "split",
        "Y",
    }

    required_predictions = {
        "source_index",
        "y_true",
        "XGBoost_probability",
        "XGBoost_prediction",
    }

    if not required_raw.issubset(raw.columns):
        raise ValueError("Raw dataset columns are incomplete.")

    if not required_split.issubset(split_df.columns):
        raise ValueError("Scaffold split columns are incomplete.")

    if not required_predictions.issubset(
        test_predictions.columns
    ):
        raise ValueError("Test prediction columns are incomplete.")

    # -----------------------------------------------------
    # Validate source indices
    # -----------------------------------------------------

    if split_df["source_index"].duplicated().any():
        raise ValueError(
            "Duplicate source_index in scaffold split."
        )

    expected_indices = set(range(len(raw)))

    observed_indices = set(
        split_df["source_index"].astype(int)
    )

    if observed_indices != expected_indices:
        raise ValueError(
            "Scaffold split does not cover exactly the "
            "original dataset source indices."
        )

    if not np.array_equal(
        raw["Y"].to_numpy(),
        np.asarray([
            int(
                split_df.loc[
                    split_df["source_index"] == i,
                    "Y"
                ].iloc[0]
            )
            for i in range(len(raw))
        ])
    ):
        raise ValueError(
            "Raw dataset and scaffold split labels do not match."
        )

    split_df["source_index"] = (
        split_df["source_index"].astype(int)
    )

    split_df["split"] = (
        split_df["split"].astype(str).str.lower()
    )

    observed_counts = (
        split_df["split"].value_counts().to_dict()
    )

    print("\nSPLIT DISTRIBUTION")
    print(
        split_df["split"].value_counts().to_string()
    )

    if observed_counts != EXPECTED_SPLIT_COUNTS:
        raise ValueError(
            f"Unexpected split counts: {observed_counts}"
        )

    print("\nDataset and split alignment: PASSED")


    # =====================================================
    # 6. GENERATE FINGERPRINTS FOR ALL COMPOUNDS
    # =====================================================

    print("\n" + "=" * 70)
    print("GENERATING MOLECULAR FINGERPRINTS")
    print("=" * 70)

    fingerprint_lookup = {}

    for source_index, row in raw.iterrows():

        smiles = str(row["SMILES"])

        fingerprint = generate_fingerprint(
            smiles,
            source_index
        )

        fingerprint_lookup[int(source_index)] = (
            fingerprint
        )

        if (
            (source_index + 1) % 1000 == 0
            or source_index + 1 == len(raw)
        ):

            print(
                f"Processed {source_index + 1:,} "
                f"/ {len(raw):,} compounds"
            )

    print("\nAll molecular fingerprints generated.")


    # =====================================================
    # 7. DEFINE TRAINING REFERENCE CHEMICAL SPACE
    # =====================================================

    train_indices = sorted(
        split_df.loc[
            split_df["split"] == "train",
            "source_index"
        ].tolist()
    )

    validation_indices = sorted(
        split_df.loc[
            split_df["split"] == "validation",
            "source_index"
        ].tolist()
    )

    test_indices = sorted(
        split_df.loc[
            split_df["split"] == "test",
            "source_index"
        ].tolist()
    )

    training_fingerprints = [
        fingerprint_lookup[index]
        for index in train_indices
    ]

    print("\nREFERENCE CHEMICAL SPACE")
    print(
        f"Training compounds: {len(train_indices):,}"
    )

    print(
        "Validation compounds:",
        len(validation_indices)
    )

    print(
        "Test compounds:",
        len(test_indices)
    )

    print(
        "\nOnly training compounds are used "
        "as similarity references."
    )


    # =====================================================
    # 8. TRAINING LEAVE-ONE-OUT SIMILARITY
    # =====================================================

    print("\n" + "=" * 70)
    print("TRAINING LEAVE-ONE-OUT SIMILARITY")
    print("=" * 70)

    train_records = calculate_nearest_similarity(
        query_indices=train_indices,
        reference_indices=train_indices,
        fingerprint_lookup=fingerprint_lookup,
        reference_fingerprints=training_fingerprints,
        exclude_self=True,
        description="Training LOO",
    )


    # =====================================================
    # 9. VALIDATION SIMILARITY
    # =====================================================

    print("\n" + "=" * 70)
    print("VALIDATION SIMILARITY")
    print("=" * 70)

    validation_records = calculate_nearest_similarity(
        query_indices=validation_indices,
        reference_indices=train_indices,
        fingerprint_lookup=fingerprint_lookup,
        reference_fingerprints=training_fingerprints,
        exclude_self=False,
        description="Validation",
    )


    # =====================================================
    # 10. TEST SIMILARITY
    # =====================================================

    print("\n" + "=" * 70)
    print("TEST SIMILARITY")
    print("=" * 70)

    test_records = calculate_nearest_similarity(
        query_indices=test_indices,
        reference_indices=train_indices,
        fingerprint_lookup=fingerprint_lookup,
        reference_fingerprints=training_fingerprints,
        exclude_self=False,
        description="Test",
    )


    # =====================================================
    # 11. DERIVE REFERENCE-COVERAGE THRESHOLD
    # =====================================================

    print("\n" + "=" * 70)
    print("DERIVING OPERATIONAL SIMILARITY THRESHOLD")
    print("=" * 70)

    train_similarities = np.asarray(
        [
            row["max_tanimoto_to_training"]
            for row in train_records
        ],
        dtype=float
    )

    threshold = float(
        np.quantile(
            train_similarities,
            THRESHOLD_QUANTILE
        )
    )

    print(
        f"\nTraining LOO {THRESHOLD_QUANTILE * 100:.0f}th percentile: "
        f"{threshold:.6f}"
    )

    print(
        "\nThis threshold is derived exclusively "
        "from the training partition."
    )


    # =====================================================
    # 12. COMBINE RESULTS
    # =====================================================

    all_records = (
        train_records
        + validation_records
        + test_records
    )

    scores = pd.DataFrame(all_records)

    metadata = split_df[
        [
            "source_index",
            "scaffold_id",
            "split",
            "Y",
        ]
    ]

    scores = scores.merge(
        metadata,
        on="source_index",
        how="left",
        validate="one_to_one"
    )

    if scores["split"].isna().any():
        raise ValueError(
            "Missing split assignments after merging."
        )

    scores["reference_coverage_threshold"] = threshold

    scores["applicability_status"] = np.where(
        scores["max_tanimoto_to_training"] >= threshold,
        "within_reference_coverage",
        "below_reference_coverage",
    )

    scores = scores.sort_values(
        ["split", "source_index"]
    ).reset_index(drop=True)

    scores.to_csv(
        OUTPUT_DIR / "applicability_domain_scores.csv",
        index=False
    )


    # =====================================================
    # 13. SIMILARITY DISTRIBUTION SUMMARY
    # =====================================================

    summary_records = []

    for split_name in [
        "train",
        "validation",
        "test",
    ]:

        subset = scores[
            scores["split"] == split_name
        ]

        similarities = subset[
            "max_tanimoto_to_training"
        ]

        below_count = int(
            (
                similarities < threshold
            ).sum()
        )

        summary_records.append({

            "split": split_name,

            "n_compounds": len(subset),

            "mean_similarity": similarities.mean(),

            "median_similarity": similarities.median(),

            "minimum_similarity": similarities.min(),

            "5th_percentile_similarity": (
                similarities.quantile(0.05)
            ),

            "95th_percentile_similarity": (
                similarities.quantile(0.95)
            ),

            "maximum_similarity": similarities.max(),

            "below_threshold_count": below_count,

            "below_threshold_pct": (
                below_count / len(subset) * 100
            ),

        })

    summary = pd.DataFrame(
        summary_records
    )

    summary.to_csv(
        OUTPUT_DIR / "applicability_domain_summary.csv",
        index=False
    )

    print("\nSIMILARITY DISTRIBUTION SUMMARY")
    print(
        summary.round(5).to_string(index=False)
    )


    # =====================================================
    # 14. TEST PERFORMANCE BY APPLICABILITY STATUS
    # =====================================================

    print("\n" + "=" * 70)
    print("TEST PERFORMANCE BY APPLICABILITY STATUS")
    print("=" * 70)

    test_scores = scores[
        scores["split"] == "test"
    ].copy()

    test_predictions = test_predictions.copy()

    test_predictions["source_index"] = (
        test_predictions["source_index"].astype(int)
    )

    test_evaluation = test_scores.merge(
        test_predictions[
            [
                "source_index",
                "y_true",
                "XGBoost_probability",
                "XGBoost_prediction",
            ]
        ],
        on="source_index",
        how="left",
        validate="one_to_one"
    )

    if test_evaluation["XGBoost_probability"].isna().any():
        raise ValueError(
            "Some test compounds lack saved XGBoost predictions."
        )

    if not np.array_equal(
        test_evaluation["Y"].to_numpy(),
        test_evaluation["y_true"].to_numpy()
    ):
        raise ValueError(
            "Test-set labels do not match saved predictions."
        )

    test_evaluation["correct_prediction"] = (
        test_evaluation["Y"]
        == test_evaluation["XGBoost_prediction"]
    )

    performance_records = []

    for status, group in test_evaluation.groupby(
        "applicability_status"
    ):

        performance_records.append({

            "applicability_status": status,

            "n_compounds": len(group),

            "accuracy": (
                group["correct_prediction"].mean()
            ),

            "error_rate": (
                1 - group["correct_prediction"].mean()
            ),

            "mean_tanimoto_similarity": (
                group["max_tanimoto_to_training"].mean()
            ),

            "mean_predicted_probability": (
                group["XGBoost_probability"].mean()
            ),

        })

    performance = pd.DataFrame(
        performance_records
    )

    performance.to_csv(
        OUTPUT_DIR / "test_performance_by_applicability_domain.csv",
        index=False
    )

    print(
        performance.round(5).to_string(index=False)
    )


    # =====================================================
    # 15. SAVE METHODOLOGY METADATA
    # =====================================================

    metadata_report = {

        "method": "Maximum Morgan fingerprint Tanimoto similarity",

        "fingerprint": {
            "type": "Morgan bit vector",
            "radius": FP_RADIUS,
            "number_of_bits": FP_SIZE,
            "chirality": USE_CHIRALITY,
            "bond_types": True,
        },

        "reference_partition": "train",

        "reference_compounds": len(train_indices),

        "training_similarity_method": (
            "Leave-one-out nearest-neighbour similarity"
        ),

        "threshold_method": (
            "Training leave-one-out similarity quantile"
        ),

        "threshold_quantile": THRESHOLD_QUANTILE,

        "operational_similarity_threshold": threshold,

        "validation_compounds": len(validation_indices),

        "test_compounds": len(test_indices),

        "limitations": [
            "The threshold is an operational reference-coverage criterion, not a calibrated probability of prediction accuracy.",
            "Morgan fingerprint Tanimoto similarity measures structural overlap, not biochemical similarity.",
            "Applicability-domain status does not establish experimental inhibition.",
            "Test results are descriptive and were not used to select the threshold."
        ],

    }

    with open(
        OUTPUT_DIR / "applicability_domain_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata_report,
            file,
            indent=4
        )


    # =====================================================
    # 16. FINAL REPORT
    # =====================================================

    print("\n" + "=" * 70)
    print("APPLICABILITY DOMAIN ANALYSIS COMPLETED")
    print("=" * 70)

    print(f"Training references: {len(train_indices):,}")
    print(f"Operational threshold: {threshold:.6f}")

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nGenerated files:")
    print("- applicability_domain_scores.csv")
    print("- applicability_domain_summary.csv")
    print("- test_performance_by_applicability_domain.csv")
    print("- applicability_domain_metadata.json")

    print("\nNo model retraining was performed.")


if __name__ == "__main__":
    main()
