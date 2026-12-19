#!/usr/bin/env python
"""Audit PubChem AID 1919971 for structure-resolved CYP3A4 outcomes.

This is an exploratory audit only. It does not create a finalized external
validation set and does not compare compounds against the Veith benchmark.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
from rdkit import Chem


def clean_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv",
        nargs="?",
        default=r"data\external\pubchem_AID_1919971.csv",
        help="Path to the downloaded PubChem AID 1919971 CSV",
    )
    parser.add_argument(
        "--outdir",
        default=r"results\external_validation\pubchem_AID_1919971_audit",
        help="Directory for audit outputs",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    outdir = Path(args.outdir)
    if not csv_path.is_file():
        print(f"ERROR: Input CSV not found: {csv_path}", file=sys.stderr)
        return 2

    # PubChem full assay CSVs contain five metadata rows between the header
    # and the first data record. Preserve the first row as the column header.
    try:
        df = pd.read_csv(csv_path, skiprows=range(1, 6), dtype=str)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: Could not read CSV: {exc}", file=sys.stderr)
        return 2

    required = {
        "PUBCHEM_SID",
        "PUBCHEM_CID",
        "PUBCHEM_EXT_DATASOURCE_SMILES",
        "PUBCHEM_ACTIVITY_OUTCOME",
        "Phenotype",
    }
    missing = sorted(required.difference(df.columns))
    if missing:
        print("ERROR: Expected columns missing: " + ", ".join(missing), file=sys.stderr)
        print("Available columns: " + ", ".join(df.columns), file=sys.stderr)
        return 2

    # Remove entirely empty records, if any.
    df = df.dropna(how="all").copy()
    df["_smiles"] = df["PUBCHEM_EXT_DATASOURCE_SMILES"].map(clean_text)
    df["_phenotype"] = df["Phenotype"].map(clean_text).str.lower()
    df["_outcome"] = df["PUBCHEM_ACTIVITY_OUTCOME"].map(clean_text).str.lower()
    df["_cid"] = df["PUBCHEM_CID"].map(clean_text)
    df["_sid"] = df["PUBCHEM_SID"].map(clean_text)

    valid_canonical: list[str] = []
    valid_flags: list[bool] = []
    invalid_reasons: list[str] = []
    for smi in df["_smiles"]:
        if not smi:
            valid_flags.append(False)
            valid_canonical.append("")
            invalid_reasons.append("missing_smiles")
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            valid_flags.append(False)
            valid_canonical.append("")
            invalid_reasons.append("invalid_smiles")
            continue
        valid_flags.append(True)
        valid_canonical.append(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
        invalid_reasons.append("")

    df["structure_valid"] = valid_flags
    df["canonical_smiles"] = valid_canonical
    df["structure_status"] = invalid_reasons

    # Conservative labels for direct enzyme inhibition only:
    # Phenotype=Inhibitor -> 1; Phenotype=Inactive -> 0.
    # Activator, fluorescent, cytotoxic and inconclusive are not negatives.
    phenotype_to_label = {"inhibitor": 1, "inactive": 0}
    df["external_label"] = df["_phenotype"].map(phenotype_to_label)
    df["label_eligible"] = df["external_label"].notna()
    df["outcome_phenotype_consistent"] = (
        ((df["_phenotype"] == "inhibitor") & (df["_outcome"] == "active"))
        | ((df["_phenotype"] == "inactive") & (df["_outcome"] == "inactive"))
    )
    df["candidate_for_review"] = df["structure_valid"] & df["label_eligible"]

    phenotype_counts = df["Phenotype"].fillna("<missing>").value_counts(dropna=False)
    outcome_counts = df["PUBCHEM_ACTIVITY_OUTCOME"].fillna("<missing>").value_counts(dropna=False)

    eligible = df.loc[df["candidate_for_review"]].copy()
    eligible["external_label"] = eligible["external_label"].astype(int)

    # Do not collapse duplicates or resolve conflicts automatically. Report them.
    canonical_group = (
        eligible.groupby("canonical_smiles", dropna=False)
        .agg(
            n_records=("canonical_smiles", "size"),
            n_labels=("external_label", "nunique"),
            labels=("external_label", lambda x: ";".join(map(str, sorted(set(x))))),
            sids=("_sid", lambda x: ";".join(sorted(set(v for v in x if v)))),
            cids=("_cid", lambda x: ";".join(sorted(set(v for v in x if v)))),
        )
        .reset_index()
    )
    conflicting = canonical_group.loc[canonical_group["n_labels"] > 1].copy()
    repeated = canonical_group.loc[canonical_group["n_records"] > 1].copy()

    outdir.mkdir(parents=True, exist_ok=True)
    # Keep audit output columns useful but avoid writing internal helper fields.
    audit_cols = [
        "PUBCHEM_SID", "PUBCHEM_CID", "PUBCHEM_EXT_DATASOURCE_SMILES",
        "PUBCHEM_ACTIVITY_OUTCOME", "Phenotype", "Potency", "Efficacy",
        "Fit_LogAC50", "Fit_R2", "Fit_CurveClass", "Compound QC",
        "structure_valid", "structure_status", "canonical_smiles",
        "external_label", "outcome_phenotype_consistent", "candidate_for_review",
    ]
    audit = df[[c for c in audit_cols if c in df.columns]].copy()
    audit.to_csv(outdir / "pubchem_AID_1919971_structure_audit.csv", index=False)
    eligible.to_csv(outdir / "pubchem_AID_1919971_candidates_for_manual_review.csv", index=False)
    canonical_group.to_csv(outdir / "canonical_structure_duplicate_audit.csv", index=False)
    conflicting.to_csv(outdir / "canonical_structure_label_conflicts.csv", index=False)

    summary_lines = [
        "PubChem AID 1919971 structure and label audit",
        "=" * 52,
        f"Input file: {csv_path}",
        f"Data records after metadata rows: {len(df)}",
        f"Unique non-empty SIDs: {df.loc[df['_sid'] != '', '_sid'].nunique()}",
        f"Unique non-empty CIDs: {df.loc[df['_cid'] != '', '_cid'].nunique()}",
        f"Rows with non-empty SMILES: {(df['_smiles'] != '').sum()}",
        f"Rows with valid RDKit SMILES: {df['structure_valid'].sum()}",
        f"Rows with missing SMILES: {(df['structure_status'] == 'missing_smiles').sum()}",
        f"Rows with invalid SMILES: {(df['structure_status'] == 'invalid_smiles').sum()}",
        f"Rows labelled Phenotype=Inhibitor: {(df['_phenotype'] == 'inhibitor').sum()}",
        f"Rows labelled Phenotype=Inactive: {(df['_phenotype'] == 'inactive').sum()}",
        f"Rows with other/missing phenotypes: {(~df['_phenotype'].isin(['inhibitor', 'inactive'])).sum()}",
        f"Rows with eligible phenotype and valid SMILES: {len(eligible)}",
        f"  Inhibitor label (1): {(eligible['external_label'] == 1).sum()}",
        f"  Inactive label (0): {(eligible['external_label'] == 0).sum()}",
        f"Candidate rows with Active/Inactive outcome consistent with phenotype: {eligible['outcome_phenotype_consistent'].sum()}",
        f"Unique canonical structures among candidate rows: {eligible['canonical_smiles'].nunique()}",
        f"Repeated canonical structures among candidates: {len(repeated)}",
        f"Canonical structures with conflicting labels: {len(conflicting)}",
        "",
        "Phenotype counts:",
        phenotype_counts.to_string(),
        "",
        "PUBCHEM_ACTIVITY_OUTCOME counts:",
        outcome_counts.to_string(),
        "",
        "IMPORTANT: Candidate rows are for manual/source review only. They are not yet",
        "an external validation set. Remove mixtures, resolve duplicate structures,",
        "check label semantics and assay compatibility, then compare against the",
        "Veith benchmark before evaluating the locked model.",
    ]
    report_path = outdir / "audit_summary.txt"
    report_path.write_text("\n".join(summary_lines), encoding="utf-8")

    print("\n".join(summary_lines))
    print("\nAudit outputs:")
    for path in sorted(outdir.iterdir()):
        if path.is_file():
            print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
