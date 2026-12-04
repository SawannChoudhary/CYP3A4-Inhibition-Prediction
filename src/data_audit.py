
"""
Dataset quality audit for CYP3A4 inhibition prediction.

This script examines the CYP3A4_Veith dataset for:
- Missing values
- Incomplete or invalid SMILES
- Inhibitor/non-inhibitor label distribution
- Duplicate molecular structures
- Potentially conflicting labels for identical structures

Original records are preserved. This script does not remove data.
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from rdkit import Chem


# --------------------------------------------------
# 1. Define project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "CYP3A4_Veith.csv"

OUTPUT_DIR = PROJECT_ROOT / "results" / "data_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

required_columns = {"SMILES", "Y"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Dataset must contain columns: {required_columns}"
    )

print("=" * 55)
print("CYP3A4 DATASET AUDIT")
print("=" * 55)

print("\nDataset shape:", df.shape)
print("\nColumn names:", df.columns.tolist())

print("\nFirst five records:")
print(df.head())


# --------------------------------------------------
# 3. Inspect missing values
# --------------------------------------------------

print("\nMissing values:")
print(df.isnull().sum())

missing_summary = df.isnull().sum()
missing_summary.rename_axis("column").reset_index(
    name="missing_count"
).to_csv(
    OUTPUT_DIR / "missing_values.csv",
    index=False
)

# --------------------------------------------------
# 4. Inspect target label distribution
# --------------------------------------------------

print("\nTarget label distribution:")

label_counts = df["Y"].value_counts(dropna=False)

print(label_counts)

print("\nTarget label percentages:")
print(df["Y"].value_counts(normalize=True, dropna=False) * 100)


# --------------------------------------------------
# 5. Validate molecular SMILES using RDKit
# --------------------------------------------------

def canonicalize_smiles(smiles):
    """Convert a valid SMILES string to canonical SMILES."""

    if pd.isna(smiles) or not str(smiles).strip():
        return None

    molecule = Chem.MolFromSmiles(str(smiles).strip())

    if molecule is None:
        return None

    return Chem.MolToSmiles(
        molecule,
        canonical=True,
        isomericSmiles=True
    )


df["canonical_smiles"] = df["SMILES"].apply(
    canonicalize_smiles
)

df["smiles_valid"] = df["canonical_smiles"].notna()

valid_count = int(df["smiles_valid"].sum())
invalid_count = int((~df["smiles_valid"]).sum())

print("\nSMILES validation:")
print("Valid structures:", valid_count)
print("Invalid structures:", invalid_count)


# --------------------------------------------------
# 6. Identify exact duplicate SMILES
# --------------------------------------------------

exact_duplicates = df[
    df.duplicated(subset=["SMILES"], keep=False)
].copy()

print("\nRows belonging to exact duplicate SMILES groups:",
      len(exact_duplicates))


# --------------------------------------------------
# 7. Identify canonical molecular duplicates
# --------------------------------------------------

valid_df = df[df["smiles_valid"]].copy()

structure_groups = (
    valid_df.groupby("canonical_smiles")
    .agg(
        record_count=("Y", "size"),
        distinct_label_count=("Y", lambda x: x.nunique(dropna=False)),
        labels=("Y", lambda x: "|".join(sorted(set(x.dropna().astype(str)))))
    )
)

canonical_duplicates = structure_groups[
    structure_groups["record_count"] > 1
].copy()

conflicting_labels = canonical_duplicates[
    canonical_duplicates["distinct_label_count"] > 1
].copy()

print("\nUnique valid molecular structures:",
      valid_df["canonical_smiles"].nunique())

print("Canonical duplicate structure groups:",
      len(canonical_duplicates))

print("Groups with conflicting labels:",
      len(conflicting_labels))


# --------------------------------------------------
# 8. Save audit findings
# --------------------------------------------------

invalid_smiles = df[~df["smiles_valid"]][["SMILES", "Y"]]

invalid_smiles.to_csv(
    OUTPUT_DIR / "invalid_smiles.csv",
    index=False
)

exact_duplicates.to_csv(
    OUTPUT_DIR / "exact_duplicate_smiles.csv",
    index=False
)

canonical_duplicates.to_csv(
    OUTPUT_DIR / "canonical_duplicate_groups.csv"
)

conflicting_labels.to_csv(
    OUTPUT_DIR / "conflicting_label_groups.csv"
)


# --------------------------------------------------
# 9. Plot target label distribution
# --------------------------------------------------

plot_counts = df["Y"].astype("string").fillna("<missing>").value_counts()

plt.figure(figsize=(7, 5))

plt.bar(plot_counts.index.astype(str), plot_counts.values)

plt.title("CYP3A4 Dataset: Target Label Distribution")
plt.xlabel("Dataset label (Y)")
plt.ylabel("Number of compounds")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "class_distribution.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 10. Save audit summary
# --------------------------------------------------

summary = [
    "CYP3A4 DATASET AUDIT SUMMARY",
    "=" * 40,
    f"Total records: {len(df)}",
    f"Valid SMILES: {valid_count}",
    f"Invalid SMILES: {invalid_count}",
    f"Unique valid structures: {valid_df['canonical_smiles'].nunique()}",
    f"Exact duplicate rows: {len(exact_duplicates)}",
    f"Canonical duplicate groups: {len(canonical_duplicates)}",
    f"Conflicting-label groups: {len(conflicting_labels)}",
    "",
    "Target label distribution:",
    label_counts.to_string()
]

summary_text = "\n".join(summary)

with open(
    OUTPUT_DIR / "audit_summary.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(summary_text)

print("\n" + summary_text)

print("\nAudit completed successfully.")
print("Results saved in:", OUTPUT_DIR)
