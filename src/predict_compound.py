
"""
CYP3A4 Inhibitor Prediction Engine

Accepts a molecular SMILES string and predicts its
assay-labelled CYP3A4 inhibition class using the
previously trained scaffold-based XGBoost model.

Feature generation exactly follows src/feature_extraction.py:
- 7 physicochemical descriptors
- 2048-bit Morgan fingerprints
- Radius 2
- Chirality enabled

No model retraining is performed.
"""

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
import joblib

from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Lipinski, rdFingerprintGenerator


# =========================================================
# 1. PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "XGBoost_scaffold_tuned.joblib"
)

FP_RADIUS = 2
FP_SIZE = 2048

# Same configuration as the original feature extraction.
FINGERPRINT_GENERATOR = (
    rdFingerprintGenerator.GetMorganGenerator(
        radius=FP_RADIUS,
        fpSize=FP_SIZE,
        includeChirality=True
    )
)


# =========================================================
# 2. DESCRIPTOR CALCULATION
# =========================================================

def calculate_descriptors(molecule):
    """
    Calculate the seven physicochemical descriptors
    used during model training.
    """

    return {
        "molecular_weight": Descriptors.MolWt(molecule),
        "logP": Descriptors.MolLogP(molecule),
        "TPSA": Descriptors.TPSA(molecule),
        "HBD": Lipinski.NumHDonors(molecule),
        "HBA": Lipinski.NumHAcceptors(molecule),
        "rotatable_bonds": Lipinski.NumRotatableBonds(molecule),
        "aromatic_rings": Lipinski.NumAromaticRings(molecule)
    }


# =========================================================
# 3. MORGAN FINGERPRINT GENERATION
# =========================================================

def calculate_fingerprint(molecule):
    """
    Generate a 2048-bit Morgan fingerprint.

    Uses the same RDKit generator configuration as
    the original feature extraction script.
    """

    fingerprint = FINGERPRINT_GENERATOR.GetFingerprint(
        molecule
    )

    fingerprint_array = np.zeros(
        FP_SIZE,
        dtype=np.int8
    )

    DataStructs.ConvertToNumpyArray(
        fingerprint,
        fingerprint_array
    )

    return fingerprint_array


# =========================================================
# 4. MOLECULAR FEATURE GENERATION
# =========================================================

def generate_features(smiles, feature_names):
    """
    Convert a SMILES string into the exact 2055-feature
    DataFrame expected by the trained model.
    """

    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("Please provide a non-empty SMILES string.")

    # Parse molecular structure.
    molecule = Chem.MolFromSmiles(smiles.strip())

    if molecule is None:
        raise ValueError(
            "Invalid SMILES. Please check the molecular structure."
        )

    # Canonical SMILES for traceability.
    canonical_smiles = Chem.MolToSmiles(
        molecule,
        canonical=True,
        isomericSmiles=True
    )

    # Calculate seven descriptors.
    descriptors = calculate_descriptors(molecule)

    # Calculate 2048 fingerprints.
    fingerprint_array = calculate_fingerprint(molecule)

    # Combine features.
    feature_values = {
        **descriptors,
        **{
            f"morgan_{i:04d}": int(fingerprint_array[i])
            for i in range(FP_SIZE)
        }
    }

    # Preserve the exact order expected by the model.
    missing = [
        name for name in feature_names
        if name not in feature_values
    ]

    if missing:
        raise ValueError(
            f"Missing model features: {missing[:10]}"
        )

    input_df = pd.DataFrame(
        [[feature_values[name] for name in feature_names]],
        columns=feature_names
    )

    if input_df.shape != (1, 2055):
        raise ValueError(
            f"Unexpected feature matrix shape: {input_df.shape}"
        )

    if not np.isfinite(input_df.to_numpy(dtype=float)).all():
        raise ValueError(
            "Generated molecular features contain non-finite values."
        )

    return input_df, canonical_smiles, molecule, descriptors


# =========================================================
# 5. LOAD TRAINED MODEL
# =========================================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    if not hasattr(model, "feature_names_in_"):
        raise ValueError(
            "Saved model does not expose feature_names_in_."
        )

    feature_names = list(model.feature_names_in_)

    if len(feature_names) != 2055:
        raise ValueError(
            f"Expected 2055 model features, got {len(feature_names)}."
        )

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "Model does not support probability prediction."
        )

    classes = np.asarray(model.classes_)

    if 1 not in classes:
        raise ValueError(
            "Positive class 1 is not available in the model."
        )

    print("Trained XGBoost model loaded successfully.")
    print(f"Expected input features: {len(feature_names)}")

    return model, feature_names


# =========================================================
# 6. PREDICT CYP3A4 INHIBITION
# =========================================================

def predict_compound(smiles, model, feature_names):
    """
    Predict the CYP3A4 inhibition class of one molecule.

    Returns predicted class, class-1 probability,
    canonical SMILES and molecular descriptors.
    """

    (
        input_features,
        canonical_smiles,
        molecule,
        descriptors
    ) = generate_features(
        smiles,
        feature_names
    )

    # Model prediction.
    predicted_label = int(
        model.predict(input_features)[0]
    )

    # Probability for each class.
    probabilities = model.predict_proba(
        input_features
    )[0]

    classes = list(model.classes_)

    positive_index = classes.index(1)

    probability_y1 = float(
        probabilities[positive_index]
    )

    if predicted_label == 1:
        prediction = "Inhibitor"
    else:
        prediction = "Non-inhibitor"

    return {
        "canonical_smiles": canonical_smiles,
        "predicted_label": predicted_label,
        "prediction": prediction,
        "probability_y1": probability_y1,
        "descriptors": descriptors,
        "molecule": molecule,
        "input_features": input_features
    }


# =========================================================
# 7. DISPLAY PREDICTION
# =========================================================

def display_result(result):

    print("\n" + "=" * 65)
    print("CYP3A4 INHIBITION PREDICTION")
    print("=" * 65)

    print("\nCanonical SMILES:")
    print(result["canonical_smiles"])

    print("\nPredicted class:")
    print(result["prediction"])

    print(
        f"\nProbability of Y=1 (inhibitor class): "
        f"{result['probability_y1']:.4f}"
    )

    print(
        f"Probability of Y=0 (non-inhibitor class): "
        f"{1 - result['probability_y1']:.4f}"
    )

    print("\nMolecular descriptors:")

    for name, value in result["descriptors"].items():

        print(f"{name:20s}: {value:.4f}")

    print(
        "\nMorgan fingerprint active bits:",
        result["input_features"].filter(
            regex=r"^morgan_"
        ).to_numpy().sum()
    )

    print("\n" + "=" * 65)

    print(
        "Interpretation: This is a computational prediction "
        "of the dataset's assay-labelled CYP3A4 class."
    )

    print(
        "It is not experimental confirmation or a clinical "
        "drug-drug interaction assessment."
    )

    print("=" * 65)


# =========================================================
# 8. COMMAND-LINE INTERFACE
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Predict assay-labelled CYP3A4 inhibition "
            "from a molecular SMILES string."
        )
    )

    parser.add_argument(
        "smiles",
        nargs="?",
        help="Molecular SMILES string"
    )

    args = parser.parse_args()

    print("=" * 65)
    print("CYP3A4 MOLECULAR PREDICTION ENGINE")
    print("=" * 65)

    try:

        model, feature_names = load_model()

        smiles = args.smiles

        if not smiles:
            smiles = input(
                "\nEnter compound SMILES: "
            ).strip()

        result = predict_compound(
            smiles,
            model,
            feature_names
        )

        display_result(result)

    except (ValueError, FileNotFoundError, RuntimeError) as error:

        print(f"\nPrediction error: {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
