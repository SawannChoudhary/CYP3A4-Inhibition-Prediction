
"""
Data splitting for CYP3A4 inhibition prediction.

Two evaluation strategies are implemented:

1. Random stratified split.
2. Bemis-Murcko scaffold-based split.

The test data remains separate from model training
and hyperparameter optimization.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedGroupKFold
)

from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


# --------------------------------------------------
# 1. Project paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "molecular_features.csv"
)

SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
RESULT_DIR = PROJECT_ROOT / "results" / "data_splitting"

SPLIT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# --------------------------------------------------
# 2. Load molecular feature matrix
# --------------------------------------------------

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Feature matrix not found: {INPUT_PATH}"
    )

df = pd.read_csv(INPUT_PATH)

required_columns = {
    "source_index",
    "canonical_smiles",
    "Y"
}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Missing required columns: "
        f"{required_columns - set(df.columns)}"
    )

if df[list(required_columns)].isnull().any().any():
    raise ValueError("Missing values found in split identifiers or labels.")

if df["source_index"].duplicated().any():
    raise ValueError("Duplicate source_index values detected.")

if not set(df["Y"].unique()).issubset({0, 1}):
    raise ValueError("Unexpected target labels.")

df = df.reset_index(drop=True)

X = df[["source_index"]]
y = df["Y"].astype(int)

print("Feature matrix shape:", df.shape)
print("Total compounds:", len(df))


# --------------------------------------------------
# 3. Create random stratified split
# --------------------------------------------------

train_idx, temporary_idx = train_test_split(
    np.arange(len(df)),
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y
)

validation_idx, test_idx = train_test_split(
    temporary_idx,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y.iloc[temporary_idx]
)

random_assignments = pd.DataFrame({
    "source_index": df["source_index"],
    "split": "unassigned",
    "Y": y
})

random_assignments.loc[train_idx, "split"] = "train"
random_assignments.loc[validation_idx, "split"] = "validation"
random_assignments.loc[test_idx, "split"] = "test"

random_assignments.to_csv(
    SPLIT_DIR / "random_split.csv",
    index=False
)


# --------------------------------------------------
# 4. Generate Bemis-Murcko scaffolds
# --------------------------------------------------

def get_scaffold(smiles):
    """
    Generate a Bemis-Murcko scaffold.

    Acyclic molecules have no conventional
    ring-based Murcko scaffold. For these molecules,
    canonical SMILES is used as a unique fallback
    group to avoid placing all acyclic compounds
    into one artificial group.
    """

    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    scaffold = MurckoScaffold.MurckoScaffoldSmiles(
        mol=molecule,
        includeChirality=False
    )

    if not scaffold:
        return "ACYCLIC_" + smiles

    return scaffold


print("\nGenerating chemical scaffolds...")

df["scaffold_id"] = df["canonical_smiles"].apply(
    get_scaffold
)

print(
    "Unique scaffolds:",
    df["scaffold_id"].nunique()
)


# --------------------------------------------------
# 5. Create scaffold-based split
# --------------------------------------------------

# Twenty approximately equal folds allow us to
# combine folds into 70% training, 15% validation
# and 15% testing while keeping scaffold groups intact.

splitter = StratifiedGroupKFold(
    n_splits=20,
    shuffle=True,
    random_state=RANDOM_STATE
)

fold_indices = list(
    splitter.split(
        X,
        y,
        groups=df["scaffold_id"]
    )
)

# Each fold represents approximately 5% of compounds.
test_idx = np.concatenate([
    fold_indices[0][1],
    fold_indices[1][1],
    fold_indices[2][1]
])

validation_idx = np.concatenate([
    fold_indices[3][1],
    fold_indices[4][1],
    fold_indices[5][1]
])

train_idx = np.concatenate([
    fold_indices[i][1]
    for i in range(6, 20)
])

scaffold_assignments = pd.DataFrame({
    "source_index": df["source_index"],
    "scaffold_id": df["scaffold_id"],
    "split": "unassigned",
    "Y": y
})

scaffold_assignments.loc[train_idx, "split"] = "train"
scaffold_assignments.loc[validation_idx, "split"] = "validation"
scaffold_assignments.loc[test_idx, "split"] = "test"

scaffold_assignments.to_csv(
    SPLIT_DIR / "scaffold_split.csv",
    index=False
)


# --------------------------------------------------
# 6. Verify scaffold separation
# --------------------------------------------------

def verify_scaffold_separation(assignments):
    scaffold_sets = {
        name: set(
            assignments.loc[
                assignments["split"] == name,
                "scaffold_id"
            ]
        )
        for name in ["train", "validation", "test"]
    }

    assert scaffold_sets["train"].isdisjoint(
        scaffold_sets["validation"]
    )

    assert scaffold_sets["train"].isdisjoint(
        scaffold_sets["test"]
    )

    assert scaffold_sets["validation"].isdisjoint(
        scaffold_sets["test"]
    )

    return True


verify_scaffold_separation(scaffold_assignments)

print("\nScaffold separation verified successfully.")


# --------------------------------------------------
# 7. Generate split summary
# --------------------------------------------------

summary_records = []

for strategy, assignments in [
    ("random", random_assignments),
    ("scaffold", scaffold_assignments)
]:

    for split_name in ["train", "validation", "test"]:

        subset = assignments[
            assignments["split"] == split_name
        ]

        counts = subset["Y"].value_counts()

        summary_records.append({
            "strategy": strategy,
            "split": split_name,
            "total_compounds": len(subset),
            "class_0": int(counts.get(0, 0)),
            "class_1": int(counts.get(1, 0)),
            "class_1_percentage": (
                subset["Y"].mean() * 100
            )
        })

summary_df = pd.DataFrame(summary_records)

summary_df.to_csv(
    RESULT_DIR / "split_summary.csv",
    index=False
)

print("\nSPLIT SUMMARY")
print("=" * 70)
print(summary_df.to_string(index=False))

print("\nRandom split size:", len(random_assignments))
print("Scaffold split size:", len(scaffold_assignments))

print("\nScaffold groups are separated across all splits.")
print("Data splitting completed successfully.")
