"""Exploratory inference for PubChem CYP3A4 activator-phenotype compounds.

This script does not retrain, tune, calibrate, or evaluate a binary classifier
against activator labels. It only reports how the locked CYP3A4 inhibitor model
scores the three records retained in the separate activator sensitivity file.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "XGBoost_scaffold_tuned.joblib"
INPUT_PATH = (
    ROOT
    / "results"
    / "external_validation"
    / "pubchem_AID_1919971_curation"
    / "locked_cohort"
    / "external_validation_activator_sensitivity.csv"
)
OUTPUT_DIR = ROOT / "results" / "external_validation" / "pubchem_AID_1919971_evaluation"
OUTPUT_PATH = OUTPUT_DIR / "activator_exploratory_predictions.csv"


def main() -> int:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Activator input file not found: {INPUT_PATH}")

    from src.predict_compound import predict_compound

    activators = pd.read_csv(INPUT_PATH)
    required = {"PUBCHEM_SID", "PUBCHEM_CID", "PUBCHEM_EXT_DATASOURCE_SMILES", "Phenotype"}
    missing = sorted(required.difference(activators.columns))
    if missing:
        raise ValueError(f"Activator input is missing required columns: {missing}")

    if len(activators) != 3:
        raise ValueError(
            f"Expected the three curated activator records, found {len(activators)}. "
            "Review the input cohort before proceeding."
        )
    if not activators["Phenotype"].astype(str).str.strip().eq("Activator").all():
        raise ValueError("The sensitivity input contains records not annotated as Activator.")
    if activators["PUBCHEM_SID"].astype(str).duplicated().any():
        raise ValueError("Duplicate PubChem SIDs found in activator input.")

    model = joblib.load(MODEL_PATH)
    if not hasattr(model, "feature_names_in_"):
        raise AttributeError("Saved pipeline does not expose feature_names_in_.")
    feature_names = list(model.feature_names_in_)
    if len(feature_names) != 2055:
        raise ValueError(f"Expected 2,055 model features, found {len(feature_names)}.")

    print("Exploratory activator inference")
    print("================================")
    print(f"Model: {MODEL_PATH.relative_to(ROOT)}")
    print(f"Input records: {len(activators)}")
    print("No retraining, tuning, recalibration, or threshold changes.")

    results: list[dict] = []
    for row_number, row in activators.iterrows():
        smiles = str(row["PUBCHEM_EXT_DATASOURCE_SMILES"]).strip()
        if not smiles or smiles.lower() == "nan":
            raise ValueError(f"Missing SMILES for PubChem SID {row['PUBCHEM_SID']}.")

        prediction = predict_compound(smiles, model, feature_names)
        p1 = float(prediction["probability_y1"])
        p0 = 1.0 - p1

        record = row.to_dict()
        record.update(
            {
                "canonical_smiles_model_input": prediction["canonical_smiles"],
                "predicted_label": int(prediction["predicted_label"]),
                "predicted_class": prediction["prediction"],
                "probability_y1_inhibitor": p1,
                "probability_y0_noninhibitor": p0,
                "inference_status": "success",
                "interpretation_note": (
                    "Exploratory score only. Activator phenotype is not a class in the "
                    "binary inhibitor model; this result is not an activator classification."
                ),
            }
        )
        results.append(record)
        print(
            f"{row['PUBCHEM_CID']}: predicted={prediction['prediction']}; "
            f"P(Y=1)={p1:.6f}; P(Y=0)={p0:.6f}"
        )

    output = pd.DataFrame(results)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_PATH, index=False)

    print("\nCompleted")
    print(f"Predictions: {len(output)} / 3")
    print(f"Output: {OUTPUT_PATH.relative_to(ROOT)}")
    print("These three records were not added to primary external-validation metrics.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
