"""Validate Streamlit batch predictions against saved scaffold-test results.

This script checks predictions/probabilities against the previously validated
XGBoost test output and independently recomputes nearest-training-reference
Tanimoto similarities using the project's RDKit Morgan fingerprint settings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

FP_RADIUS = 2
FP_SIZE = 2048
FINGERPRINT_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=FP_RADIUS,
    fpSize=FP_SIZE,
    includeChirality=True,
    useBondTypes=True,
)
PROBABILITY_TOLERANCE = 1e-6
SIMILARITY_TOLERANCE = 1e-12


def require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns.difference(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing required column(s): {', '.join(missing)}")


def safe_bool(value: bool) -> str:
    return "PASS" if bool(value) else "FAIL"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare batch-app predictions with validated scaffold-test results."
    )
    parser.add_argument(
        "--predictions",
        default="results/batch_validation/scaffold_test_batch_predictions.csv",
        help="Downloaded Streamlit batch-output CSV.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    predictions_path = Path(args.predictions)
    if not predictions_path.is_absolute():
        predictions_path = root / predictions_path

    raw_path = root / "data" / "raw" / "CYP3A4_Veith.csv"
    split_path = root / "data" / "processed" / "splits" / "scaffold_split.csv"
    saved_test_path = (
        root / "results" / "scaffold_evaluation" / "final_test" / "scaffold_test_predictions.csv"
    )
    metadata_path = root / "results" / "applicability_domain" / "applicability_domain_metadata.json"

    required_paths = [predictions_path, raw_path, split_path, saved_test_path, metadata_path]
    missing_paths = [str(path) for path in required_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(
            "Required validation file(s) not found:\n" + "\n".join(missing_paths)
        )

    batch = pd.read_csv(predictions_path)
    raw = pd.read_csv(raw_path)
    split = pd.read_csv(split_path)
    saved = pd.read_csv(saved_test_path)
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata: dict[str, Any] = json.load(handle)

    require_columns(
        batch,
        {
            "source_index", "Y", "SMILES", "model_status", "predicted_label",
            "probability_y1", "probability_y0", "max_training_tanimoto",
            "reference_coverage", "nearest_training_source_index",
            "nearest_training_assay_label", "nearest_training_smiles",
        },
        "Batch export",
    )
    require_columns(raw, {"SMILES", "Y"}, "Raw dataset")
    require_columns(split, {"source_index", "split", "Y"}, "Scaffold split")
    require_columns(
        saved,
        {"source_index", "y_true", "XGBoost_probability", "XGBoost_prediction"},
        "Saved scaffold-test predictions",
    )

    for frame, column, label in (
        (batch, "source_index", "Batch export"),
        (split, "source_index", "Scaffold split"),
        (saved, "source_index", "Saved predictions"),
    ):
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype(int)
        if frame[column].duplicated().any():
            raise ValueError(f"Duplicate source_index values found in {label}.")

    batch["Y"] = pd.to_numeric(batch["Y"], errors="raise").astype(int)
    batch["predicted_label"] = pd.to_numeric(
        batch["predicted_label"], errors="coerce"
    )
    batch["probability_y1"] = pd.to_numeric(batch["probability_y1"], errors="coerce")
    batch["probability_y0"] = pd.to_numeric(batch["probability_y0"], errors="coerce")
    batch["max_training_tanimoto"] = pd.to_numeric(
        batch["max_training_tanimoto"], errors="coerce"
    )
    batch["nearest_training_source_index"] = pd.to_numeric(
        batch["nearest_training_source_index"], errors="coerce"
    )
    batch["nearest_training_assay_label"] = pd.to_numeric(
        batch["nearest_training_assay_label"], errors="coerce"
    )

    split["split"] = split["split"].astype(str).str.strip().str.lower()
    split["Y"] = pd.to_numeric(split["Y"], errors="raise").astype(int)
    saved["y_true"] = pd.to_numeric(saved["y_true"], errors="raise").astype(int)
    saved["XGBoost_probability"] = pd.to_numeric(
        saved["XGBoost_probability"], errors="raise"
    )
    saved["XGBoost_prediction"] = pd.to_numeric(
        saved["XGBoost_prediction"], errors="raise"
    ).astype(int)

    test_indices = sorted(
        split.loc[split["split"] == "test", "source_index"].tolist()
    )
    if len(test_indices) != 1941:
        raise ValueError(f"Expected 1,941 test indices, found {len(test_indices)}.")

    expected_indices = set(test_indices)
    observed_indices = set(batch["source_index"].tolist())
    exact_index_set = expected_indices == observed_indices
    correct_row_count = len(batch) == len(test_indices)

    batch = batch.sort_values("source_index").reset_index(drop=True)
    batch_indexed = batch.set_index("source_index")
    saved_indexed = saved.set_index("source_index")
    raw_indexed = raw.copy()
    raw_indexed.index.name = "source_index"

    same_model_status = batch["model_status"].eq("Success").all()
    no_invalid_rows = int((batch["model_status"] != "Success").sum()) == 0
    labels_match_raw = (
        batch_indexed.loc[test_indices, "Y"].to_numpy()
        == pd.to_numeric(raw_indexed.loc[test_indices, "Y"], errors="raise").astype(int).to_numpy()
    ).all()
    labels_match_saved = (
        batch_indexed.loc[test_indices, "Y"].to_numpy()
        == saved_indexed.loc[test_indices, "y_true"].reindex(test_indices).to_numpy()
    ).all()

    app_labels = batch_indexed.loc[test_indices, "predicted_label"].to_numpy(dtype=float)
    saved_labels = saved_indexed["XGBoost_prediction"].reindex(test_indices).to_numpy(dtype=float)
    predicted_classes_match = np.isfinite(app_labels).all() and np.array_equal(
        app_labels.astype(int), saved_labels.astype(int)
    )

    app_probabilities = batch_indexed.loc[test_indices, "probability_y1"].to_numpy(dtype=float)
    saved_probabilities = saved_indexed["XGBoost_probability"].reindex(test_indices).to_numpy(dtype=float)
    probability_differences = np.abs(app_probabilities - saved_probabilities)
    max_probability_difference = float(np.nanmax(probability_differences))
    probabilities_match = (
        np.isfinite(app_probabilities).all()
        and np.isfinite(saved_probabilities).all()
        and max_probability_difference <= PROBABILITY_TOLERANCE
    )

    probability_sums = (
        batch_indexed.loc[test_indices, "probability_y1"].to_numpy(dtype=float)
        + batch_indexed.loc[test_indices, "probability_y0"].to_numpy(dtype=float)
    )
    probability_columns_sum_to_one = (
        np.isfinite(probability_sums).all()
        and np.allclose(probability_sums, 1.0, atol=PROBABILITY_TOLERANCE, rtol=0.0)
    )

    threshold = float(metadata["operational_similarity_threshold"])
    train_indices = sorted(
        split.loc[split["split"] == "train", "source_index"].tolist()
    )
    if len(train_indices) != int(metadata["reference_compounds"]):
        raise ValueError(
            "Training reference count does not match applicability-domain metadata."
        )

    reference_records = raw.iloc[train_indices][["SMILES", "Y"]].copy().reset_index(drop=True)
    reference_records.insert(0, "source_index", train_indices)
    reference_fingerprints = []
    for record in reference_records.itertuples(index=False):
        molecule = Chem.MolFromSmiles(str(record.SMILES))
        if molecule is None:
            raise ValueError(
                f"Invalid training-reference SMILES at source_index {record.source_index}."
            )
        reference_fingerprints.append(FINGERPRINT_GENERATOR.GetFingerprint(molecule))

    recomputed_similarity: list[float] = []
    recomputed_nearest_index: list[int] = []
    recomputed_nearest_label: list[int] = []
    for row in batch_indexed.loc[test_indices].itertuples():
        molecule = Chem.MolFromSmiles(str(row.SMILES))
        if molecule is None:
            raise ValueError(f"Invalid test SMILES at source_index {row.Index}.")
        query_fp = FINGERPRINT_GENERATOR.GetFingerprint(molecule)
        similarities = DataStructs.BulkTanimotoSimilarity(
            query_fp, reference_fingerprints
        )
        nearest_position = int(np.argmax(similarities))
        nearest = reference_records.iloc[nearest_position]
        recomputed_similarity.append(float(similarities[nearest_position]))
        recomputed_nearest_index.append(int(nearest["source_index"]))
        recomputed_nearest_label.append(int(nearest["Y"]))

    app_similarities = batch_indexed.loc[test_indices, "max_training_tanimoto"].to_numpy(dtype=float)
    similarity_differences = np.abs(app_similarities - np.asarray(recomputed_similarity))
    max_similarity_difference = float(np.nanmax(similarity_differences))
    similarities_match = (
        np.isfinite(app_similarities).all()
        and max_similarity_difference <= SIMILARITY_TOLERANCE
    )

    app_nearest_indices = batch_indexed.loc[test_indices, "nearest_training_source_index"].to_numpy(dtype=float)
    nearest_indices_match = (
        np.isfinite(app_nearest_indices).all()
        and np.array_equal(app_nearest_indices.astype(int), np.asarray(recomputed_nearest_index))
    )
    app_nearest_labels = batch_indexed.loc[test_indices, "nearest_training_assay_label"].to_numpy(dtype=float)
    nearest_labels_match = (
        np.isfinite(app_nearest_labels).all()
        and np.array_equal(app_nearest_labels.astype(int), np.asarray(recomputed_nearest_label))
    )

    expected_coverage = np.where(
        np.asarray(recomputed_similarity) >= threshold,
        "Within reference coverage",
        "Below reference coverage",
    )
    observed_coverage = batch_indexed.loc[test_indices, "reference_coverage"].astype(str).to_numpy()
    coverage_matches = np.array_equal(observed_coverage, expected_coverage)

    y_true = batch_indexed.loc[test_indices, "Y"].to_numpy(dtype=int)
    app_binary_predictions = app_labels.astype(int)
    metrics = {
        "accuracy": accuracy_score(y_true, app_binary_predictions),
        "balanced_accuracy": balanced_accuracy_score(y_true, app_binary_predictions),
        "precision": precision_score(y_true, app_binary_predictions, zero_division=0),
        "recall": recall_score(y_true, app_binary_predictions, zero_division=0),
        "f1": f1_score(y_true, app_binary_predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, app_probabilities),
        "average_precision": average_precision_score(y_true, app_probabilities),
        "mcc": matthews_corrcoef(y_true, app_binary_predictions),
    }

    checks = [
        ("Exactly 1,941 test rows", correct_row_count),
        ("Exact held-out source_index set", exact_index_set),
        ("All rows have successful model status", same_model_status),
        ("No invalid or failed predictions", no_invalid_rows),
        ("Input labels match raw dataset", bool(labels_match_raw)),
        ("Input labels match saved test labels", bool(labels_match_saved)),
        ("Predicted classes match saved XGBoost results", bool(predicted_classes_match)),
        (f"Probabilities match saved results (max abs diff <= {PROBABILITY_TOLERANCE:g})", bool(probabilities_match)),
        ("Class probabilities sum to 1", bool(probability_columns_sum_to_one)),
        (f"Tanimoto values match independent RDKit recomputation (tol {SIMILARITY_TOLERANCE:g})", bool(similarities_match)),
        ("Nearest training source indices match", bool(nearest_indices_match)),
        ("Nearest training assay labels match", bool(nearest_labels_match)),
        ("Applicability-domain status matches recomputed threshold", bool(coverage_matches)),
    ]

    output_dir = root / "results" / "batch_validation"
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison = pd.DataFrame(
        {
            "source_index": test_indices,
            "y_true": y_true,
            "batch_predicted_label": app_labels.astype(int),
            "saved_predicted_label": saved_labels.astype(int),
            "batch_probability_y1": app_probabilities,
            "saved_probability_y1": saved_probabilities,
            "absolute_probability_difference": probability_differences,
            "batch_max_training_tanimoto": app_similarities,
            "recomputed_max_training_tanimoto": recomputed_similarity,
            "absolute_similarity_difference": similarity_differences,
            "batch_nearest_training_source_index": app_nearest_indices.astype(int),
            "recomputed_nearest_training_source_index": recomputed_nearest_index,
            "batch_reference_coverage": observed_coverage,
            "recomputed_reference_coverage": expected_coverage,
        }
    )
    comparison.to_csv(output_dir / "batch_validation_comparison.csv", index=False)

    with (output_dir / "validation_report.txt").open("w", encoding="utf-8") as handle:
        handle.write("CYP3A4 Streamlit Batch Prediction Validation\n")
        handle.write("=" * 48 + "\n\n")
        handle.write(f"Batch output: {predictions_path}\n")
        handle.write(f"Rows checked: {len(batch):,}\n")
        handle.write(f"Training references: {len(train_indices):,}\n")
        handle.write(f"Applicability-domain threshold: {threshold:.6f}\n\n")
        handle.write("Validation checks\n")
        handle.write("-" * 24 + "\n")
        for label, passed in checks:
            handle.write(f"{safe_bool(passed):4s} | {label}\n")
        handle.write(f"\nMaximum absolute probability difference: {max_probability_difference:.12g}\n")
        handle.write(f"Maximum absolute Tanimoto difference: {max_similarity_difference:.12g}\n")
        handle.write("\nMetrics reproduced from batch predictions\n")
        handle.write("-" * 42 + "\n")
        for metric_name, metric_value in metrics.items():
            handle.write(f"{metric_name}: {metric_value:.6f}\n")

    summary = pd.DataFrame(
        [{"check": label, "result": safe_bool(passed)} for label, passed in checks]
        + [{"check": f"Metric: {name}", "result": f"{value:.6f}"} for name, value in metrics.items()]
    )
    summary.to_csv(output_dir / "validation_summary.csv", index=False)

    print("\nCYP3A4 batch validation results")
    print("=" * 36)
    for label, passed in checks:
        print(f"{safe_bool(passed):4s} | {label}")
    print(f"\nMaximum probability difference: {max_probability_difference:.12g}")
    print(f"Maximum Tanimoto difference:   {max_similarity_difference:.12g}")
    print("\nBatch-derived test metrics:")
    for metric_name, metric_value in metrics.items():
        print(f"  {metric_name:20s} {metric_value:.6f}")
    print(f"\nDetailed report: {output_dir / 'validation_report.txt'}")
    print(f"Row comparison:  {output_dir / 'batch_validation_comparison.csv'}")

    all_passed = all(passed for _, passed in checks)
    if not all_passed:
        print("\nOne or more validation checks failed. Do not commit this milestone yet.")
        return 1
    print("\nAll batch validation checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
