
"""
Batch validation of the CYP3A4 prediction engine.

Validates the inference pipeline against all 1,941 compounds
in the saved scaffold-held-out test predictions.

Checks:
1. Source-index alignment.
2. Exact 2055-feature reconstruction.
3. Prediction probability reproduction.
4. Binary prediction reproduction.

No model retraining is performed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from predict_compound import generate_features


# =========================================================
# 1. PROJECT PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "models" / "XGBoost_scaffold_tuned.joblib"
)

FEATURE_FILE = (
    ROOT / "data" / "processed" / "molecular_features.csv"
)

TEST_PREDICTIONS_FILE = (
    ROOT
    / "results"
    / "scaffold_evaluation"
    / "final_test"
    / "scaffold_test_predictions.csv"
)

OUTPUT_DIR = (
    ROOT / "results" / "inference_validation"
)

OUTPUT_FILE = (
    OUTPUT_DIR / "scaffold_test_inference_validation.csv"
)

FEATURE_TOLERANCE = 1e-12
PROBABILITY_TOLERANCE = 1e-6


# =========================================================
# 2. LOAD AND VALIDATE INPUTS
# =========================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("SCAFFOLD TEST INFERENCE VALIDATION")
    print("=" * 65)

    for path in [
        MODEL_PATH,
        FEATURE_FILE,
        TEST_PREDICTIONS_FILE,
    ]:

        if not path.exists():
            raise FileNotFoundError(path)

    model = joblib.load(MODEL_PATH)

    features = pd.read_csv(FEATURE_FILE)

    saved_predictions = pd.read_csv(
        TEST_PREDICTIONS_FILE
    )

    print("\nINPUT DIMENSIONS")
    print("Feature matrix:", features.shape)
    print("Saved test predictions:", saved_predictions.shape)

    feature_names = list(model.feature_names_in_)

    if len(feature_names) != 2055:
        raise ValueError(
            f"Expected 2055 features, found {len(feature_names)}."
        )

    required_columns = {
        "source_index",
        "SMILES",
        "Y",
        *feature_names,
    }

    missing = required_columns - set(features.columns)

    if missing:
        raise ValueError(
            f"Feature matrix missing columns: {list(missing)[:15]}"
        )

    prediction_columns = {
        "source_index",
        "y_true",
        "XGBoost_probability",
        "XGBoost_prediction",
    }

    missing = prediction_columns - set(saved_predictions.columns)

    if missing:
        raise ValueError(
            f"Saved predictions missing columns: {missing}"
        )

    if features["source_index"].duplicated().any():
        raise ValueError("Duplicate source indices in feature matrix.")

    if saved_predictions["source_index"].duplicated().any():
        raise ValueError("Duplicate source indices in test predictions.")

    feature_lookup = features.set_index(
        "source_index",
        drop=False
    )

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError("Positive class 1 not found.")

    positive_class_index = classes.index(1)

    print("\nModel features:", len(feature_names))
    print("Model classes:", classes)
    print("Source-index checks: PASSED")


    # =====================================================
    # 3. BATCH VALIDATION
    # =====================================================

    records = []

    total_feature_mismatches = 0

    for position, (_, test_row) in enumerate(
        saved_predictions.iterrows(),
        start=1
    ):

        source_index = int(test_row["source_index"])

        if source_index not in feature_lookup.index:
            raise KeyError(
                f"Source index not found: {source_index}"
            )

        original_row = feature_lookup.loc[source_index]

        smiles = str(original_row["SMILES"])

        # Verify the saved test-set label.
        actual_y = int(original_row["Y"])

        saved_y = int(test_row["y_true"])

        if actual_y != saved_y:
            raise ValueError(
                f"Label mismatch at source index {source_index}."
            )

        # -------------------------------------------------
        # Original saved feature vector
        # -------------------------------------------------

        original_input = pd.DataFrame(
            [
                original_row[feature_names].to_numpy(
                    dtype=float
                )
            ],
            columns=feature_names
        )

        # -------------------------------------------------
        # Generate features from SMILES using inference code
        # -------------------------------------------------

        generated_input, canonical_smiles, molecule, descriptors = (
            generate_features(
                smiles,
                feature_names
            )
        )

        original_values = original_input.iloc[0].to_numpy(
            dtype=float
        )

        generated_values = generated_input.iloc[0].to_numpy(
            dtype=float
        )

        feature_differences = np.abs(
            original_values - generated_values
        )

        mismatching_features = int(
            np.count_nonzero(
                feature_differences > FEATURE_TOLERANCE
            )
        )

        total_feature_mismatches += mismatching_features

        maximum_feature_difference = float(
            feature_differences.max()
        )

        features_match = (
            mismatching_features == 0
        )

        # -------------------------------------------------
        # Predict using original saved features
        # -------------------------------------------------

        original_probabilities = model.predict_proba(
            original_input
        )[0]

        original_probability = float(
            original_probabilities[positive_class_index]
        )

        original_prediction = int(
            model.predict(original_input)[0]
        )

        # -------------------------------------------------
        # Predict using regenerated features
        # -------------------------------------------------

        generated_probabilities = model.predict_proba(
            generated_input
        )[0]

        generated_probability = float(
            generated_probabilities[positive_class_index]
        )

        generated_prediction = int(
            model.predict(generated_input)[0]
        )

        # -------------------------------------------------
        # Compare against saved test prediction
        # -------------------------------------------------

        saved_probability = float(
            test_row["XGBoost_probability"]
        )

        saved_prediction = int(
            test_row["XGBoost_prediction"]
        )

        probability_difference = abs(
            generated_probability - saved_probability
        )

        original_probability_difference = abs(
            original_probability - saved_probability
        )

        probability_match = (
            probability_difference <= PROBABILITY_TOLERANCE
        )

        prediction_match = (
            generated_prediction == saved_prediction
        )

        records.append({

            "source_index": source_index,

            "SMILES": smiles,

            "y_true": actual_y,

            "saved_probability": saved_probability,

            "original_feature_probability": original_probability,

            "generated_feature_probability": generated_probability,

            "probability_difference": probability_difference,

            "original_probability_difference": (
                original_probability_difference
            ),

            "saved_prediction": saved_prediction,

            "generated_prediction": generated_prediction,

            "feature_mismatches": mismatching_features,

            "max_feature_difference": (
                maximum_feature_difference
            ),

            "features_match": features_match,

            "probability_match": probability_match,

            "prediction_match": prediction_match,

        })

        if position % 100 == 0:
            print(
                f"Validated {position:,} / "
                f"{len(saved_predictions):,} compounds"
            )


    # =====================================================
    # 4. BUILD VALIDATION REPORT
    # =====================================================

    results = pd.DataFrame(records)

    results.to_csv(
        OUTPUT_FILE,
        index=False
    )

    feature_matches = int(
        results["features_match"].sum()
    )

    probability_matches = int(
        results["probability_match"].sum()
    )

    prediction_matches = int(
        results["prediction_match"].sum()
    )

    maximum_probability_difference = float(
        results["probability_difference"].max()
    )

    maximum_feature_difference = float(
        results["max_feature_difference"].max()
    )

    # =====================================================
    # 5. FINAL SUMMARY
    # =====================================================

    print("\n" + "=" * 65)
    print("BATCH VALIDATION RESULTS")
    print("=" * 65)

    print(
        f"Test compounds validated: {len(results):,}"
    )

    print(
        f"Exact feature matches: "
        f"{feature_matches:,}/{len(results):,}"
    )

    print(
        f"Total mismatching feature positions: "
        f"{total_feature_mismatches:,}"
    )

    print(
        f"Maximum feature difference: "
        f"{maximum_feature_difference:.12g}"
    )

    print(
        f"Probability matches: "
        f"{probability_matches:,}/{len(results):,}"
    )

    print(
        f"Maximum probability difference: "
        f"{maximum_probability_difference:.12g}"
    )

    print(
        f"Predicted class matches: "
        f"{prediction_matches:,}/{len(results):,}"
    )

    passed = (
        feature_matches == len(results)
        and probability_matches == len(results)
        and prediction_matches == len(results)
        and total_feature_mismatches == 0
    )

    print("\n" + "=" * 65)

    if passed:
        print("FINAL STATUS: ALL CHECKS PASSED")
    else:
        print("FINAL STATUS: VALIDATION FAILED")
        print(
            "Inspect the CSV report for discrepancies."
        )

    print("=" * 65)

    print("\nDetailed report:")
    print(OUTPUT_FILE)

    if not passed:
        raise RuntimeError(
            "Inference validation did not pass all checks."
        )


if __name__ == "__main__":
    main()
