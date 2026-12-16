"""Prepare all held-out scaffold-test compounds for the Streamlit batch app.

Run from the project root or directly with an absolute Python path. The output
CSV preserves source_index and the true assay label so batch results can later
be compared with the project's saved independent-test predictions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a CSV containing the full scaffold-held-out test set."
    )
    parser.add_argument(
        "--output",
        default="data/processed/scaffold_test_batch_input.csv",
        help="Output CSV path, relative to the project root unless absolute.",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    raw_path = project_root / "data" / "raw" / "CYP3A4_Veith.csv"
    split_path = project_root / "data" / "processed" / "splits" / "scaffold_split.csv"
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_root / output_path

    for required_path in (raw_path, split_path):
        if not required_path.is_file():
            raise FileNotFoundError(f"Required project file not found: {required_path}")

    raw = pd.read_csv(raw_path)
    split = pd.read_csv(split_path)

    if not {"SMILES", "Y"}.issubset(raw.columns):
        raise ValueError("CYP3A4_Veith.csv must contain SMILES and Y columns.")
    if not {"source_index", "split", "Y"}.issubset(split.columns):
        raise ValueError(
            "scaffold_split.csv must contain source_index, split and Y columns."
        )

    split["source_index"] = pd.to_numeric(
        split["source_index"], errors="raise"
    ).astype(int)
    split["Y"] = pd.to_numeric(split["Y"], errors="raise").astype(int)
    split["split"] = split["split"].astype(str).str.strip().str.lower()

    if split["source_index"].duplicated().any():
        raise ValueError("Duplicate source_index values found in scaffold_split.csv.")

    test_indices = sorted(
        split.loc[split["split"] == "test", "source_index"].tolist()
    )
    if len(test_indices) != 1941:
        raise ValueError(
            f"Expected 1,941 held-out scaffold-test compounds, found {len(test_indices)}."
        )
    if not test_indices or min(test_indices) < 0 or max(test_indices) >= len(raw):
        raise ValueError("Test source_index values fall outside the raw dataset rows.")

    raw_labels = pd.to_numeric(raw["Y"], errors="raise").astype(int)
    split_labels = split.set_index("source_index")["Y"]
    aligned_split_labels = split_labels.reindex(test_indices).to_numpy()
    actual_labels = raw_labels.iloc[test_indices].to_numpy()
    if not (actual_labels == aligned_split_labels).all():
        raise ValueError("Raw dataset labels and scaffold split labels do not agree.")

    result = raw.iloc[test_indices][["SMILES", "Y"]].copy().reset_index(drop=True)
    result.insert(0, "source_index", test_indices)
    if result["SMILES"].isna().any() or result["SMILES"].astype(str).str.strip().eq("").any():
        raise ValueError("Missing or empty SMILES found in the held-out test set.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)

    counts = result["Y"].value_counts().sort_index().to_dict()
    print("Scaffold test batch CSV created successfully.")
    print(f"Output: {output_path}")
    print(f"Rows: {len(result):,}")
    print(f"Columns: {', '.join(result.columns)}")
    print(f"Class counts: Y=0: {counts.get(0, 0):,}; Y=1: {counts.get(1, 0):,}")
    print("Source indices are sorted and Y is retained for independent verification.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
