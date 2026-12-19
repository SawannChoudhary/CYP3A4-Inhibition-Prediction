#!/usr/bin/env python3
"""Prepare the curated PubChem AID 1919971 external-validation cohort.

The combined overlap audit output intentionally contains identity/overlap
metadata but not the raw PubChem SMILES. This script joins the original
PubChem SMILES back by unique PubChem SID before cohort creation.

No model predictions are run and no model is retrained or modified.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parent
BASE = (
    ROOT
    / "results"
    / "external_validation"
    / "pubchem_AID_1919971_curation"
)
INPUT = BASE / "combined_overlap_audit" / "provisional_candidates_with_assay_metadata.csv"
RAW_PUBCHEM = ROOT / "data" / "external" / "pubchem_AID_1919971.csv"
OUTPUT_DIR = BASE / "locked_cohort"

SID_COL = "PUBCHEM_SID"
CID_COL = "PUBCHEM_CID"
SMILES_COL = "PUBCHEM_EXT_DATASOURCE_SMILES"
PHENOTYPE_COL = "Phenotype"
LABEL_COL = "paper_binary_label"

RAW_METADATA_COLUMNS = [
    SID_COL,
    CID_COL,
    SMILES_COL,
    "Phenotype",
    "PUBCHEM_ACTIVITY_OUTCOME",
    "PUBCHEM_ACTIVITY_SCORE",
    "Potency",
    "Efficacy",
    "Fit_LogAC50",
    "Fit_HillSlope",
    "Fit_R2",
    "Fit_CurveClass",
    "Curve_Description",
    "Analysis Comment",
    "Compound QC",
]


def canonical_isomeric_smiles(value: object) -> str | None:
    if pd.isna(value) or not str(value).strip():
        return None
    mol = Chem.MolFromSmiles(str(value).strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def clean_string_column(frame: pd.DataFrame, column: str) -> None:
    frame[column] = frame[column].fillna("").astype(str).str.strip()


def main() -> int:
    if not INPUT.exists():
        print(f"ERROR: required provisional candidate file not found:\n{INPUT}")
        return 1
    if not RAW_PUBCHEM.exists():
        print(f"ERROR: original PubChem CSV not found:\n{RAW_PUBCHEM}")
        return 1

    candidates = pd.read_csv(INPUT, dtype=str, low_memory=False)
    raw = pd.read_csv(
        RAW_PUBCHEM,
        skiprows=range(1, 6),
        dtype=str,
        low_memory=False,
    )

    for frame, name in [(candidates, "provisional candidate file"), (raw, "raw PubChem file")]:
        if SID_COL not in frame.columns:
            print(f"ERROR: {name} is missing {SID_COL}.")
            print(f"Available columns: {list(frame.columns)}")
            return 1
        clean_string_column(frame, SID_COL)
        if frame[SID_COL].eq("").any() or frame[SID_COL].duplicated().any():
            print(f"ERROR: {name} contains missing or duplicate PubChem SIDs.")
            return 1

    raw_required = [SID_COL, CID_COL, SMILES_COL]
    missing_raw = [column for column in raw_required if column not in raw.columns]
    if missing_raw:
        print(f"ERROR: raw PubChem file is missing required columns: {missing_raw}")
        print(f"Available columns: {list(raw.columns)}")
        return 1

    # The prior metadata merge retained assay annotations but omitted source SMILES.
    # Join raw SMILES (and raw CID for cross-checking) by unique PubChem SID.
    raw_keep_columns = [
        column for column in RAW_METADATA_COLUMNS if column in raw.columns
    ]
    raw_subset = raw[raw_keep_columns].copy()
    for column in raw_subset.columns:
        if column != SID_COL:
            clean_string_column(raw_subset, column)

    candidate_sids = set(candidates[SID_COL])
    raw_sids = set(raw_subset[SID_COL])
    missing_sids = sorted(candidate_sids - raw_sids)
    if missing_sids:
        print(f"ERROR: {len(missing_sids)} candidate SIDs were not found in raw PubChem data.")
        print("First missing SIDs:", missing_sids[:20])
        return 1

    # Avoid duplicate assay metadata columns: the candidate metadata file already
    # contains these. Only bring in SMILES and CID under temporary names for checks.
    raw_identity = raw_subset[[SID_COL, CID_COL, SMILES_COL]].copy()
    raw_identity = raw_identity.rename(columns={CID_COL: "_raw_PUBCHEM_CID", SMILES_COL: "_raw_source_SMILES"})
    df = candidates.merge(
        raw_identity,
        on=SID_COL,
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    if not df["_merge"].eq("both").all():
        print("ERROR: some provisional candidates failed to match the raw PubChem file.")
        print(df.loc[df["_merge"] != "both", [SID_COL, "_merge"]].to_string(index=False))
        return 1
    df = df.drop(columns="_merge")

    # Cross-check CID provenance before attaching source SMILES.
    if CID_COL not in df.columns:
        print(f"ERROR: provisional candidate file is missing {CID_COL}.")
        return 1
    candidate_cid = df[CID_COL].fillna("").astype(str).str.strip()
    raw_cid = df["_raw_PUBCHEM_CID"].fillna("").astype(str).str.strip()
    cid_disagreement = candidate_cid.ne(raw_cid)
    if cid_disagreement.any():
        print("ERROR: candidate CIDs disagree with raw PubChem CIDs for these SIDs:")
        print(df.loc[cid_disagreement, [SID_COL, CID_COL, "_raw_PUBCHEM_CID"]].to_string(index=False))
        return 1

    # If an earlier copy of the SMILES column is present, verify it rather than
    # silently overwriting it. Otherwise attach the omitted source column.
    if SMILES_COL in df.columns:
        existing = df[SMILES_COL].fillna("").astype(str).str.strip()
        incoming = df["_raw_source_SMILES"].fillna("").astype(str).str.strip()
        mismatch = existing.ne(incoming)
        if mismatch.any():
            print("ERROR: existing SMILES disagree with raw PubChem source for some SIDs.")
            print(df.loc[mismatch, [SID_COL, SMILES_COL, "_raw_source_SMILES"]].to_string(index=False))
            return 1
        df[SMILES_COL] = existing
    else:
        df[SMILES_COL] = df["_raw_source_SMILES"]

    df = df.drop(columns=["_raw_PUBCHEM_CID", "_raw_source_SMILES"])

    required = [SID_COL, CID_COL, SMILES_COL, PHENOTYPE_COL, LABEL_COL]
    missing = [column for column in required if column not in df.columns]
    if missing:
        print(f"ERROR: missing required columns after source merge: {missing}")
        print(f"Available columns: {list(df.columns)}")
        return 1

    for column in [SID_COL, CID_COL, SMILES_COL, PHENOTYPE_COL]:
        clean_string_column(df, column)

    labels = pd.to_numeric(df[LABEL_COL], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        print("ERROR: paper_binary_label must contain only 0 and 1.")
        print(df.loc[labels.isna() | ~labels.isin([0, 1]), [SID_COL, LABEL_COL]].to_string(index=False))
        return 1
    df[LABEL_COL] = labels.astype(int)

    phenotype = df[PHENOTYPE_COL].str.casefold()
    allowed = {"inhibitor", "inactive", "activator"}
    unexpected = sorted(set(phenotype) - allowed)
    if unexpected:
        print(f"ERROR: unexpected or missing phenotypes: {unexpected}")
        return 1

    if len(df) != 180:
        print(f"ERROR: expected 180 provisional no-flag candidates, found {len(df)}.")
        print("Re-check the combined overlap audit before locking this cohort.")
        return 1

    # Recheck that the input is genuinely the no-flag subset.
    flag_columns = [
        "identity_overlap_flag",
        "connectivity_only_flag",
        "parent_standardization_flag",
        "multifragment_flag",
        "standardization_error_flag",
        "flagged_by_either_audit",
    ]
    for column in flag_columns:
        if column in df.columns:
            flags = df[column].astype(str).str.strip().str.casefold().isin(
                {"true", "1", "yes"}
            )
            if flags.any():
                print(f"ERROR: supposedly provisional clean set contains {int(flags.sum())} rows flagged by {column}.")
                return 1

    df["canonical_isomeric_smiles_audit"] = df[SMILES_COL].map(canonical_isomeric_smiles)
    invalid = df["canonical_isomeric_smiles_audit"].isna()
    if invalid.any():
        print(f"ERROR: {int(invalid.sum())} candidate structures failed RDKit parsing.")
        print(df.loc[invalid, [SID_COL, CID_COL, SMILES_COL]].to_string(index=False))
        return 1

    duplicate_smiles = df["canonical_isomeric_smiles_audit"].duplicated(keep=False)
    if duplicate_smiles.any():
        print("ERROR: duplicate canonical isomeric structures found in provisional cohort.")
        print(df.loc[duplicate_smiles, [SID_COL, CID_COL, "canonical_isomeric_smiles_audit"]].to_string(index=False))
        return 1

    activator_mask = phenotype.eq("activator")
    primary = df.loc[~activator_mask].copy()
    activators = df.loc[activator_mask].copy()

    def label_rationale(row: pd.Series) -> str:
        ph = str(row[PHENOTYPE_COL]).casefold()
        y = int(row[LABEL_COL])
        curve = pd.to_numeric(pd.Series([row.get("Fit_CurveClass")]), errors="coerce").iloc[0]
        efficacy = pd.to_numeric(pd.Series([row.get("Efficacy")]), errors="coerce").iloc[0]
        if ph == "inactive":
            return (
                "Source phenotype is Inactive; retained as Y=0 under the curated NCATS binary activity-profile definition. "
                "Original PubChem outcome and curve fields are preserved."
            )
        if ph == "inhibitor" and y == 1:
            return (
                "Meets the NCATS paper activity-profile criterion: negative curve class and efficacy >50%."
            )
        if ph == "inhibitor" and y == 0:
            return (
                "Inhibitor phenotype, but does not meet the paper's binary activity-profile threshold "
                f"(curve class={curve}; efficacy={efficacy}); retained as Y=0 under that rule. "
                "Flagged as a threshold-negative subgroup for interpretation."
            )
        return "Not assigned to primary cohort."

    primary["external_label"] = primary[LABEL_COL].astype(int)
    primary["label_rationale"] = primary.apply(label_rationale, axis=1)
    primary["cohort_role"] = "primary_external_binary_inhibition"

    activators["external_label"] = pd.NA
    activators["label_rationale"] = (
        "Activator phenotype excluded from the primary inhibitor/non-inhibitor cohort; retained separately for sensitivity analysis."
    )
    activators["cohort_role"] = "activator_sensitivity_only"

    counts = primary["external_label"].value_counts().to_dict()
    y0, y1 = int(counts.get(0, 0)), int(counts.get(1, 0))
    expected = (len(primary), len(activators), y0, y1)
    if expected != (177, 3, 132, 45):
        print(
            "ERROR: cohort counts differ from the reviewed expected values. "
            f"Observed primary={len(primary)}, activators={len(activators)}, Y0={y0}, Y1={y1}."
        )
        print("No cohort files were written. Review the curation inputs.")
        return 1

    # Manifest preserves all 180 provisional candidates and their inclusion decisions.
    manifest = df.copy()
    manifest["cohort_decision"] = "include_primary"
    manifest["cohort_exclusion_reason"] = ""
    manifest.loc[activator_mask, "cohort_decision"] = "exclude_primary_keep_sensitivity"
    manifest.loc[activator_mask, "cohort_exclusion_reason"] = (
        "Activator phenotype is not treated as an ordinary inactive compound in the primary binary inhibition cohort."
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    primary_path = OUTPUT_DIR / "external_validation_primary_cohort.csv"
    activator_path = OUTPUT_DIR / "external_validation_activator_sensitivity.csv"
    manifest_path = OUTPUT_DIR / "external_validation_cohort_manifest.csv"
    summary_path = OUTPUT_DIR / "external_validation_cohort_summary.txt"

    primary.to_csv(primary_path, index=False)
    activators.to_csv(activator_path, index=False)
    manifest.to_csv(manifest_path, index=False)

    prevalence = y1 / len(primary)
    threshold_negative = int(
        ((primary[PHENOTYPE_COL].str.casefold() == "inhibitor")
         & (primary["external_label"] == 0)).sum()
    )
    source_outcome_counts = primary["PUBCHEM_ACTIVITY_OUTCOME"].fillna("Missing").value_counts().to_dict()

    summary_lines = [
        "PubChem AID 1919971 external validation cohort curation",
        "=======================================================",
        f"Provisional no-flag candidates: {len(df)}",
        f"Primary binary inhibition cohort: {len(primary)}",
        f"  Y=1 inhibitor: {y1}",
        f"  Y=0 non-inhibitor: {y0}",
        f"  Positive prevalence: {prevalence:.6f} ({prevalence:.2%})",
        f"Activator records held separately: {len(activators)}",
        f"Inhibitor-phenotype records assigned threshold-negative Y=0: {threshold_negative}",
        "",
        "PubChem activity outcomes among primary cohort:",
        *[f"  {key}: {value}" for key, value in sorted(source_outcome_counts.items())],
        "",
        "Curation policy:",
        "- The cohort is provisional with respect to chemical independence: no identity/connectivity flags were detected by the combined RDKit and Standard InChI screens, but exhaustive chemical equivalence cannot be guaranteed.",
        "- Primary labels retain the curated NCATS paper binary activity-profile label.",
        "- Activator phenotypes are excluded from the primary binary inhibition cohort and saved separately.",
        "- Inhibitor-phenotype records that do not meet the paper's activity threshold remain Y=0 and are flagged in label_rationale.",
        "- Source SMILES and PubChem identifiers were rejoined from the original AID CSV by unique PubChem SID; CIDs were cross-checked.",
        "- Original assay annotations and overlap-audit fields are preserved.",
        "- No model predictions were run; no model was retrained or modified.",
        "",
        "Files:",
        f"- {primary_path.relative_to(ROOT)}",
        f"- {activator_path.relative_to(ROOT)}",
        f"- {manifest_path.relative_to(ROOT)}",
    ]
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("External validation cohort curation")
    print("====================================")
    print(f"Provisional no-flag candidates: {len(df)}")
    print(f"Primary cohort: {len(primary)}")
    print(f"  Inhibitors (Y=1): {y1}")
    print(f"  Non-inhibitors (Y=0): {y0}")
    print(f"  Positive prevalence: {prevalence:.2%}")
    print(f"Activator records held separately: {len(activators)}")
    print(f"Inhibitor phenotype but threshold-negative (Y=0): {threshold_negative}")
    print("Source SMILES: successfully joined from original PubChem CSV by SID")
    print("PubChem CID consistency: verified")
    print("Canonical isomeric SMILES duplicates in primary candidate set: 0")
    print("\nOutputs:")
    print(f"  {primary_path.relative_to(ROOT)}")
    print(f"  {activator_path.relative_to(ROOT)}")
    print(f"  {manifest_path.relative_to(ROOT)}")
    print(f"  {summary_path.relative_to(ROOT)}")
    print("\nNo model predictions were run.")
    print("Review the cohort manifest and summary before model evaluation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
