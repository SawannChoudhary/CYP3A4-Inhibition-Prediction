
"""
Molecular Feature Extraction for CYP3A4 Inhibition Prediction

Purpose:
Convert molecular SMILES into numerical features using:
1. Morgan fingerprints
2. Physicochemical descriptors

The original SMILES and target label are retained for traceability.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Descriptors, Lipinski
from rdkit.Chem import rdFingerprintGenerator


# --------------------------------------------------
# 1. Define project paths and parameters
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "CYP3A4_Veith.csv"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results" / "feature_extraction"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FP_RADIUS = 2
FP_SIZE = 2048


# --------------------------------------------------
# 2. Initialize Morgan fingerprint generator
# --------------------------------------------------

fingerprint_generator = (
    rdFingerprintGenerator.GetMorganGenerator(
        radius=FP_RADIUS,
        fpSize=FP_SIZE,
        includeChirality=True
    )
)

fingerprint_columns = [
    f"morgan_{i:04d}" for i in range(FP_SIZE)
]


# --------------------------------------------------
# 3. Define physicochemical descriptors
# --------------------------------------------------

def calculate_descriptors(molecule):
    """
    Calculate selected physicochemical descriptors
    for a valid RDKit molecule.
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


# --------------------------------------------------
# 4. Load the dataset
# --------------------------------------------------

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {INPUT_PATH}"
    )

df = pd.read_csv(INPUT_PATH)

required_columns = {"SMILES", "Y"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Required columns are missing: {required_columns}"
    )

if df["SMILES"].isna().any() or df["Y"].isna().any():
    raise ValueError("Missing SMILES or target labels detected.")

if not set(df["Y"].unique()).issubset({0, 1}):
    raise ValueError("Unexpected target label values detected.")

print("Dataset loaded:", df.shape)


# --------------------------------------------------
# 5. Extract molecular features
# --------------------------------------------------

metadata_records = []
fingerprint_records = []
failed_records = []

for source_index, row in df.iterrows():

    smiles = str(row["SMILES"])
    label = int(row["Y"])

    # Convert SMILES into an RDKit molecule
    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None:
        failed_records.append({
            "source_index": source_index,
            "SMILES": smiles,
            "reason": "Invalid SMILES"
        })
        continue

    try:
        # Standard canonical SMILES representation
        canonical_smiles = Chem.MolToSmiles(
            molecule,
            canonical=True,
            isomericSmiles=True
        )

        # Extract molecular descriptors
        descriptors = calculate_descriptors(molecule)

        # Generate Morgan fingerprint
        fingerprint = fingerprint_generator.GetFingerprint(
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

        # Store metadata and descriptors
        metadata_records.append({
            "source_index": source_index,
            "SMILES": smiles,
            "canonical_smiles": canonical_smiles,
            "Y": label,
            **descriptors
        })

        fingerprint_records.append(fingerprint_array)

    except Exception as error:

        failed_records.append({
            "source_index": source_index,
            "SMILES": smiles,
            "reason": str(error)
        })


# --------------------------------------------------
# 6. Construct the molecular feature matrix
# --------------------------------------------------

metadata_df = pd.DataFrame(metadata_records)

fingerprint_df = pd.DataFrame(
    fingerprint_records,
    columns=fingerprint_columns
)

feature_matrix = pd.concat(
    [metadata_df, fingerprint_df],
    axis=1
)

# Save full feature matrix locally
feature_matrix.to_csv(
    OUTPUT_DIR / "molecular_features.csv",
    index=False
)


# --------------------------------------------------
# 7. Save feature extraction reports
# --------------------------------------------------

descriptor_columns = [
    "molecular_weight",
    "logP",
    "TPSA",
    "HBD",
    "HBA",
    "rotatable_bonds",
    "aromatic_rings"
]

# Statistical summary of descriptors
descriptor_summary = (
    feature_matrix[descriptor_columns]
    .describe()
    .T
)

descriptor_summary.to_csv(
    RESULTS_DIR / "descriptor_statistics.csv"
)

# Save a small preview for GitHub documentation
preview_columns = (
    ["source_index", "SMILES", "canonical_smiles", "Y"]
    + descriptor_columns
    + fingerprint_columns[:12]
)

feature_matrix[preview_columns].head(10).to_csv(
    RESULTS_DIR / "feature_matrix_preview.csv",
    index=False
)

# Save failed records, if any
if failed_records:
    pd.DataFrame(failed_records).to_csv(
        RESULTS_DIR / "feature_extraction_failures.csv",
        index=False
    )


# --------------------------------------------------
# 8. Generate extraction summary
# --------------------------------------------------

number_of_compounds = len(feature_matrix)
number_of_fingerprints = len(fingerprint_columns)

summary = f"""
CYP3A4 MOLECULAR FEATURE EXTRACTION REPORT
===========================================

RDKit version: {rdBase.rdkitVersion}

Input records: {len(df)}
Successfully processed: {number_of_compounds}
Failed records: {len(failed_records)}

Morgan fingerprint:
Radius: {FP_RADIUS}
Fingerprint size: {FP_SIZE}
Chirality included: True

Physicochemical descriptors:
{descriptor_columns}

Final feature matrix shape: {feature_matrix.shape}

Target distribution:
{feature_matrix['Y'].value_counts().to_string()}

Full feature matrix:
data/processed/molecular_features.csv
"""

with open(
    RESULTS_DIR / "feature_extraction_summary.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(summary)

print(summary)
print("Feature extraction completed successfully.")

