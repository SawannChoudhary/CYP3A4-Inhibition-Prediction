
"""
Map important Morgan fingerprint bits to representative molecular environments.

Uses the same recorded fingerprint configuration as the project:
- Morgan radius: 2
- Fingerprint size: 2048 bits
- Chirality: enabled

Input:
    data/raw/CYP3A4_Veith.csv

Outputs:
    results/shap_analysis/morgan_bit_interpretation/
"""

from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw, AllChem

# ---------------------------------------------------------
# 1. PROJECT PATHS AND FINGERPRINT SETTINGS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_ROOT / "data" / "raw" / "CYP3A4_Veith.csv"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "shap_analysis"
    / "morgan_bit_interpretation"
)

IMAGE_DIR = OUTPUT_DIR / "molecular_environments"

RADIUS = 2
N_BITS = 2048
USE_CHIRALITY = True

# Important bits identified in the SHAP analysis.
# Bit 456 is included because its presence showed a
# predominantly negative contribution in the beeswarm.
TARGET_BITS = [
    1603,
    1536,
    1152,
    1750,
    1114,
    1863,
    389,
    714,
    802,
    456,
]


# ---------------------------------------------------------
# 2. MORGAN FINGERPRINT AND ENVIRONMENT FUNCTIONS
# ---------------------------------------------------------

# Create the Morgan generator once.
MORGAN_GENERATOR = AllChem.GetMorganGenerator(
    radius=RADIUS,
    fpSize=N_BITS,
    includeChirality=USE_CHIRALITY,
    useBondTypes=True,
)


def generate_fingerprint(mol):
    """
    Generate Morgan fingerprints using the modern RDKit API.
    Also retrieve the bit-to-molecular-environment mapping.
    """
    additional_output = AllChem.AdditionalOutput()
    additional_output.CollectBitInfoMap()

    fingerprint = MORGAN_GENERATOR.GetFingerprint(
        mol,
        additionalOutput=additional_output
    )

    bit_info = additional_output.GetBitInfoMap()

    return fingerprint, bit_info
def extract_environment(mol, atom_idx, radius):
    """
    Extract the local molecular environment associated with
    a Morgan fingerprint bit.
    """

    bond_ids = sorted(
        Chem.FindAtomEnvironmentOfRadiusN(
            mol,
            radius,
            atom_idx
        )
    )

    atom_ids = {atom_idx}

    for bond_id in bond_ids:
        bond = mol.GetBondWithIdx(bond_id)
        atom_ids.add(bond.GetBeginAtomIdx())
        atom_ids.add(bond.GetEndAtomIdx())

    atom_ids = sorted(atom_ids)

    environment_smiles = Chem.MolFragmentToSmiles(
        mol,
        atomsToUse=atom_ids,
        bondsToUse=bond_ids,
        canonical=True,
        isomericSmiles=True,
    )

    return environment_smiles, atom_ids, bond_ids

# ---------------------------------------------------------
# 3. MAIN ANALYSIS
# ---------------------------------------------------------

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    print("=" * 65)
    print("MORGAN FINGERPRINT BIT INTERPRETATION")
    print("=" * 65)

    print(f"\nInput dataset: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    required_columns = {"SMILES", "Y"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"Expected columns {required_columns}, "
            f"but found {list(df.columns)}"
        )

    if not set(df["Y"].dropna().unique()).issubset({0, 1}):
        raise ValueError("Y must contain binary labels 0 and 1.")

    print(f"Dataset records: {len(df):,}")
    print(f"Target bits: {TARGET_BITS}")

    presence_records = []
    environment_records = []

    invalid_count = 0

    # -----------------------------------------------------
    # 4. PROCESS EVERY COMPOUND
    # -----------------------------------------------------

    for source_index, row in df.iterrows():

        smiles = str(row["SMILES"])
        label = int(row["Y"])

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            invalid_count += 1
            continue

        _, bit_info = generate_fingerprint(mol)

        # Check each target bit.
        for bit_id in TARGET_BITS:

            if bit_id not in bit_info:
                continue

            # One presence record per compound and bit.
            presence_records.append({
                "source_index": source_index,
                "bit_id": bit_id,
                "Y": label,
                "SMILES": smiles,
            })

            # Retrieve individual environments activating
            # this bit in the molecule.
            seen_environments = set()

            for atom_idx, radius in bit_info[bit_id]:

                environment_smiles, atom_ids, bond_ids = (
                    extract_environment(
                        mol,
                        atom_idx,
                        radius
                    )
                )

                env_key = (
                    radius,
                    environment_smiles
                )

                if env_key in seen_environments:
                    continue

                seen_environments.add(env_key)

                environment_records.append({
                    "source_index": source_index,
                    "bit_id": bit_id,
                    "radius": radius,
                    "environment_smiles": environment_smiles,
                    "Y": label,
                    "SMILES": smiles,
                })

        if (source_index + 1) % 1000 == 0:
            print(
                f"Processed {source_index + 1:,} "
                f"/ {len(df):,} compounds"
            )

    # -----------------------------------------------------
    # 5. CREATE DATAFRAMES
    # -----------------------------------------------------

    presence_df = pd.DataFrame(presence_records)
    environment_df = pd.DataFrame(environment_records)

    if presence_df.empty:
        raise RuntimeError(
            "None of the target fingerprint bits were found."
        )

    # Remove any repeated molecule-environment combinations.
    if not environment_df.empty:
        environment_df = environment_df.drop_duplicates(
            subset=[
                "source_index",
                "bit_id",
                "radius",
                "environment_smiles",
            ]
        )

    # -----------------------------------------------------
    # 6. BIT PRESENCE SUMMARY
    # -----------------------------------------------------

    presence_summary = (
        presence_df
        .groupby("bit_id")
        .agg(
            n_compounds=("source_index", "nunique"),
            n_Y0=("Y", lambda x: int((x == 0).sum())),
            n_Y1=("Y", lambda x: int((x == 1).sum())),
        )
        .reset_index()
    )

    presence_summary["Y1_fraction"] = (
        presence_summary["n_Y1"]
        / presence_summary["n_compounds"]
    )

    presence_summary.to_csv(
        OUTPUT_DIR / "bit_presence_summary.csv",
        index=False
    )

    # -----------------------------------------------------
    # 7. ENVIRONMENT VARIANT SUMMARY
    # -----------------------------------------------------

    if not environment_df.empty:

        environment_summary = (
            environment_df
            .groupby([
                "bit_id",
                "radius",
                "environment_smiles",
            ])
            .agg(
                n_compounds=("source_index", "nunique"),
                n_Y0=("Y", lambda x: int((x == 0).sum())),
                n_Y1=("Y", lambda x: int((x == 1).sum())),
            )
            .reset_index()
        )

        environment_summary["Y1_fraction"] = (
            environment_summary["n_Y1"]
            / environment_summary["n_compounds"]
        )

        environment_summary = environment_summary.sort_values(
            ["bit_id", "n_compounds"],
            ascending=[True, False]
        )

        environment_summary.to_csv(
            OUTPUT_DIR / "bit_environment_summary.csv",
            index=False
        )

    else:
        environment_summary = pd.DataFrame()

    # -----------------------------------------------------
    # 8. SAVE REPRESENTATIVE COMPOUNDS
    # -----------------------------------------------------

    example_records = []

    for bit_id in TARGET_BITS:

        bit_compounds = presence_df[
            presence_df["bit_id"] == bit_id
        ]

        # Include up to five examples from each label.
        for label in [0, 1]:

            examples = (
                bit_compounds[
                    bit_compounds["Y"] == label
                ]
                .drop_duplicates("source_index")
                .head(5)
            )

            for _, example in examples.iterrows():
                example_records.append(example.to_dict())

    examples_df = pd.DataFrame(example_records)

    examples_df.to_csv(
        OUTPUT_DIR / "bit_compound_examples.csv",
        index=False
    )

    # -----------------------------------------------------
    # 9. GENERATE MOLECULAR ENVIRONMENT IMAGES
    # -----------------------------------------------------

    print("\nGenerating molecular environment images...")

    image_count = 0

    for bit_id in TARGET_BITS:

        if environment_summary.empty:
            continue

        bit_variants = environment_summary[
            environment_summary["bit_id"] == bit_id
        ].head(3)

        for variant_rank, (_, variant) in enumerate(
            bit_variants.iterrows(),
            start=1
        ):

            radius = int(variant["radius"])
            env_smiles = variant["environment_smiles"]

            candidates = environment_df[
                (environment_df["bit_id"] == bit_id)
                & (environment_df["radius"] == radius)
                & (
                    environment_df["environment_smiles"]
                    == env_smiles
                )
            ]

            if candidates.empty:
                continue

            representative = candidates.iloc[0]

            mol = Chem.MolFromSmiles(
                representative["SMILES"]
            )

            if mol is None:
                continue

            _, bit_info = generate_fingerprint(mol)

            matching_atoms = None
            matching_bonds = None

            for atom_idx, occurrence_radius in bit_info.get(
                bit_id, []
            ):

                if occurrence_radius != radius:
                    continue

                current_env, atom_ids, bond_ids = (
                    extract_environment(
                        mol,
                        atom_idx,
                        occurrence_radius
                    )
                )

                if current_env == env_smiles:
                    matching_atoms = atom_ids
                    matching_bonds = bond_ids
                    break

            if matching_atoms is None:
                continue

            filename = (
                f"bit_{bit_id:04d}_variant_{variant_rank}.png"
            )

            image_path = IMAGE_DIR / filename

            legend = (
                f"Morgan bit {bit_id} | "
                f"Radius {radius} | "
                f"Source index {int(representative['source_index'])} | "
                f"Y={int(representative['Y'])}"
            )

            Draw.MolToFile(
                mol,
                str(image_path),
                size=(1000, 650),
                legend=legend,
                highlightAtoms=matching_atoms,
                highlightBonds=matching_bonds,
            )

            image_count += 1

    # -----------------------------------------------------
    # 10. FINAL REPORT
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("ANALYSIS COMPLETED")
    print("=" * 65)

    print(f"Total compounds: {len(df):,}")
    print(f"Invalid SMILES: {invalid_count}")
    print(f"Target bits analysed: {len(TARGET_BITS)}")
    print(f"Image files generated: {image_count}")

    print("\nBIT PRESENCE SUMMARY")
    print(presence_summary.to_string(index=False))

    print("\nOUTPUT FILES")
    print(f"Output directory: {OUTPUT_DIR}")

    print("\nGenerated files:")
    print("- bit_presence_summary.csv")
    print("- bit_environment_summary.csv")
    print("- bit_compound_examples.csv")
    print("- molecular_environments/")

    print("\nInterpretation caution:")
    print(
        "A Morgan bit is a hashed feature. Different molecular "
        "environments can map to the same bit."
    )
    print(
        "These results describe structural patterns associated "
        "with model features, not causal biological mechanisms."
    )


if __name__ == "__main__":
    main()
