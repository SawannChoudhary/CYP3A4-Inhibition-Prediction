
"""
Dataset-wide verification of Morgan fingerprint equivalence.

Compares the saved 2048-bit fingerprint features with fingerprints
generated using RDKit MorganGenerator.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem


# ---------------------------------------------------------
# 1. PATHS AND SETTINGS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = ROOT / "data" / "raw" / "CYP3A4_Veith.csv"
FEATURE_FILE = ROOT / "data" / "processed" / "molecular_features.csv"

RADIUS = 2
N_BITS = 2048
USE_CHIRALITY = True


# ---------------------------------------------------------
# 2. HELPER FUNCTIONS
# ---------------------------------------------------------

def find_column(df, name):

    matches = [
        col for col in df.columns
        if str(col).strip().lower() == name.lower()
    ]

    return matches[0] if matches else None


def identify_morgan_columns(columns):

    results = []

    for column in columns:

        match = re.search(
            r"morgan[_-]?0*(\d+)$",
            str(column).lower()
        )

        if match:
            results.append(
                (int(match.group(1)), column)
            )

    results.sort(key=lambda item: item[0])

    return results


# ---------------------------------------------------------
# 3. MAIN VERIFICATION
# ---------------------------------------------------------

def main():

    print("=" * 65)
    print("DATASET-WIDE MORGAN FINGERPRINT VERIFICATION")
    print("=" * 65)

    # -----------------------------------------------------
    # LOAD DATA
    # -----------------------------------------------------

    if not RAW_FILE.exists():
        raise FileNotFoundError(RAW_FILE)

    if not FEATURE_FILE.exists():
        raise FileNotFoundError(FEATURE_FILE)

    raw = pd.read_csv(RAW_FILE)
    features = pd.read_csv(FEATURE_FILE)

    print(f"\nRaw dataset: {raw.shape}")
    print(f"Saved feature matrix: {features.shape}")

    if len(raw) != len(features):
        raise ValueError("Dataset row counts do not match.")

    # -----------------------------------------------------
    # VERIFY SMILES ALIGNMENT
    # -----------------------------------------------------

    raw_smiles_col = find_column(raw, "SMILES")
    feature_smiles_col = find_column(features, "SMILES")

    if raw_smiles_col is None or feature_smiles_col is None:
        raise ValueError("SMILES column missing.")

    raw_smiles = raw[raw_smiles_col].astype(str).to_numpy()

    feature_smiles = (
        features[feature_smiles_col]
        .astype(str)
        .to_numpy()
    )

    if not np.array_equal(raw_smiles, feature_smiles):
        raise ValueError("SMILES row alignment failed.")

    print("\nSMILES row alignment: PASSED")

    # -----------------------------------------------------
    # VERIFY LABEL ALIGNMENT
    # -----------------------------------------------------

    raw_y_col = find_column(raw, "Y")
    feature_y_col = find_column(features, "Y")

    if raw_y_col is not None and feature_y_col is not None:

        labels_match = np.array_equal(
            raw[raw_y_col].to_numpy(),
            features[feature_y_col].to_numpy()
        )

        if not labels_match:
            raise ValueError("Label alignment failed.")

        print("Label alignment: PASSED")

    # -----------------------------------------------------
    # IDENTIFY SAVED MORGAN COLUMNS
    # -----------------------------------------------------

    identified = identify_morgan_columns(features.columns)

    if len(identified) != N_BITS:
        raise ValueError(
            f"Expected {N_BITS} Morgan columns, "
            f"found {len(identified)}."
        )

    bit_indices = [item[0] for item in identified]

    if bit_indices != list(range(N_BITS)):
        raise ValueError(
            "Morgan bit columns do not cover indices 0-2047."
        )

    fingerprint_columns = [
        item[1] for item in identified
    ]

    saved_values = features[
        fingerprint_columns
    ].to_numpy()

    if not np.isfinite(saved_values).all():
        raise ValueError("Saved features contain missing values.")

    if not np.isin(saved_values, [0, 1]).all():
        raise ValueError("Saved fingerprints are not binary.")

    saved_matrix = saved_values.astype(np.uint8)

    print(f"\nMorgan columns identified: {len(fingerprint_columns)}")
    print(f"Saved fingerprint matrix: {saved_matrix.shape}")

    # -----------------------------------------------------
    # CREATE MORGAN GENERATOR
    # -----------------------------------------------------

    generator = AllChem.GetMorganGenerator(
        radius=RADIUS,
        fpSize=N_BITS,
        includeChirality=USE_CHIRALITY,
        useBondTypes=True
    )

    print("\nFingerprint configuration:")
    print(f"Radius: {RADIUS}")
    print(f"Fingerprint size: {N_BITS}")
    print(f"Chirality: {USE_CHIRALITY}")
    print("Bond types: True")

    # -----------------------------------------------------
    # REGENERATE ALL FINGERPRINTS
    # -----------------------------------------------------

    generated_matrix = np.zeros(
        (len(raw_smiles), N_BITS),
        dtype=np.uint8
    )

    invalid_count = 0

    for i, smiles in enumerate(raw_smiles):

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            invalid_count += 1
            continue

        fingerprint = generator.GetFingerprint(mol)

        # Use a separate contiguous 1D array for RDKit.
        bit_array = np.zeros(
            N_BITS,
            dtype=np.int8
        )

        DataStructs.ConvertToNumpyArray(
            fingerprint,
            bit_array
        )

        generated_matrix[i, :] = bit_array

        if (i + 1) % 1000 == 0:
            print(
                f"Processed {i + 1:,} / {len(raw_smiles):,}"
            )

    if invalid_count:
        raise ValueError(
            f"Invalid SMILES encountered: {invalid_count}"
        )

    # -----------------------------------------------------
    # EXACT COMPARISON
    # -----------------------------------------------------

    equality_matrix = (
        generated_matrix == saved_matrix
    )

    identical = bool(equality_matrix.all())

    differing_positions = int(
        np.count_nonzero(~equality_matrix)
    )

    differing_compounds = int(
        np.count_nonzero(
            np.any(~equality_matrix, axis=1)
        )
    )

    # -----------------------------------------------------
    # RESULTS
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("VERIFICATION RESULTS")
    print("=" * 65)

    print(f"Compounds checked: {len(raw_smiles):,}")
    print(f"Invalid SMILES: {invalid_count}")
    print(f"Different compounds: {differing_compounds}")
    print(f"Different fingerprint positions: {differing_positions}")

    print(f"\nExact dataset-wide equivalence: {identical}")

    if identical:

        print("\nSUCCESS!")
        print(
            "MorganGenerator reproduces all saved "
            "fingerprints exactly."
        )

    else:

        first = int(
            np.flatnonzero(
                np.any(~equality_matrix, axis=1)
            )[0]
        )

        print("\nVERIFICATION FAILED")

        print(f"First mismatched row: {first}")
        print(f"SMILES: {raw_smiles[first]}")

        print(
            "Saved active bits:",
            np.flatnonzero(saved_matrix[first]).tolist()
        )

        print(
            "Generated active bits:",
            np.flatnonzero(generated_matrix[first]).tolist()
        )

        raise ValueError(
            "Fingerprint mismatch. Investigate before "
            "accepting molecular interpretations."
        )


if __name__ == "__main__":
    main()
