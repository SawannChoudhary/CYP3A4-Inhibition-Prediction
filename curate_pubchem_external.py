#!/usr/bin/env python
"""Curate structure-resolved CYP3A4 records from PubChem AID 1919971.

Applies the binary activity rule described by Yasgar et al. (2023):
active when curve class/rank is negative and efficacy > 50%; all records
not meeting that criterion are non-inhibitors for this binary endpoint.

The script preserves phenotype/outcome fields, flags missing curve parameters,
excludes no structures silently, and compares canonical structures with the
Veith benchmark. It creates candidate/audit files only; it does not run the
trained model or declare the final external cohort locked.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
from rdkit import Chem

ROOT = Path(__file__).resolve().parent
PUBCHEM_PATH = ROOT / "data" / "external" / "pubchem_AID_1919971.csv"
VEITH_PATH = ROOT / "data" / "raw" / "CYP3A4_Veith.csv"
OUT_DIR = ROOT / "results" / "external_validation" / "pubchem_AID_1919971_curation"

SMILES_COL = "PUBCHEM_EXT_DATASOURCE_SMILES"
PHENOTYPE_COL = "Phenotype"
OUTCOME_COL = "PUBCHEM_ACTIVITY_OUTCOME"


def clean_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip()


def canonicalize(smiles: Any) -> str | None:
    if smiles is None or pd.isna(smiles):
        return None
    value = str(smiles).strip()
    if not value:
        return None
    mol = Chem.MolFromSmiles(value)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def read_pubchem(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"PubChem CSV not found: {path}")
    # PubChem AID CSV has five metadata rows after the header.
    df = pd.read_csv(path, skiprows=range(1, 6), dtype=str, low_memory=False)
    required = ["PUBCHEM_SID", "PUBCHEM_CID", SMILES_COL, PHENOTYPE_COL,
                OUTCOME_COL, "Fit_CurveClass", "Efficacy"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"PubChem CSV is missing required columns: {missing}")
    for col in [SMILES_COL, PHENOTYPE_COL, OUTCOME_COL, "PUBCHEM_SID", "PUBCHEM_CID"]:
        df[col] = clean_text(df[col])
    return df


def read_veith(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Veith raw dataset not found: {path}")
    df = pd.read_csv(path)
    if not {"SMILES", "Y"}.issubset(df.columns):
        raise ValueError("Veith dataset must contain SMILES and Y columns")
    return df


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = read_pubchem(PUBCHEM_PATH)
    raw["Fit_CurveClass_numeric"] = pd.to_numeric(raw["Fit_CurveClass"], errors="coerce")
    raw["Efficacy_numeric"] = pd.to_numeric(raw["Efficacy"], errors="coerce")
    raw["canonical_smiles"] = raw[SMILES_COL].map(canonicalize)
    raw["structure_valid"] = raw["canonical_smiles"].notna()

    # Include only records with a valid single-molecule structure.
    structured = raw.loc[raw["structure_valid"]].copy()

    # Published binary rule for these qHTS activity profiles:
    # negative curve rank AND efficacy > 50% => active; all others => inactive.
    has_curve_data = (
        structured["Fit_CurveClass_numeric"].notna()
        & structured["Efficacy_numeric"].notna()
    )
    active_by_rule = (
        structured["Fit_CurveClass_numeric"].lt(0)
        & structured["Efficacy_numeric"].gt(50)
    )
    structured["paper_binary_label"] = active_by_rule.astype(int)
    structured["curve_measurements_available"] = has_curve_data

    reasons = []
    for idx, row in structured.iterrows():
        if bool(active_by_rule.loc[idx]):
            reason = "active: negative curve rank and efficacy > 50%"
        elif not bool(has_curve_data.loc[idx]):
            reason = "non-inhibitor: no qualifying inhibitory curve; source outcome/phenotype retained"
        elif str(row[PHENOTYPE_COL]).strip().lower() == "activator":
            reason = "non-inhibitor for inhibition endpoint: source phenotype is activator"
        else:
            reason = "non-inhibitor: did not meet published active criterion"
        reasons.append(reason)
    structured["label_reason"] = reasons

    # Audit repeated external canonical structures and any label conflicts.
    duplicate_mask = structured.duplicated("canonical_smiles", keep=False)
    duplicate_audit = structured.loc[duplicate_mask, [
        "PUBCHEM_SID", "PUBCHEM_CID", SMILES_COL, "canonical_smiles",
        PHENOTYPE_COL, OUTCOME_COL, "paper_binary_label"
    ]].sort_values("canonical_smiles")

    conflict_rows = []
    for canonical, group in structured.groupby("canonical_smiles", dropna=False):
        labels = sorted(group["paper_binary_label"].dropna().unique().tolist())
        if len(labels) > 1:
            conflict_rows.append({
                "canonical_smiles": canonical,
                "labels": ";".join(map(str, labels)),
                "n_records": len(group),
                "SIDs": ";".join(group["PUBCHEM_SID"].tolist()),
                "CIDs": ";".join(group["PUBCHEM_CID"].tolist()),
            })
    conflict_audit = pd.DataFrame(conflict_rows, columns=[
        "canonical_smiles", "labels", "n_records", "SIDs", "CIDs"
    ])

    # Compare to exact canonical structures in the Veith benchmark.
    veith = read_veith(VEITH_PATH)
    veith["source_index"] = range(len(veith))
    veith["canonical_smiles"] = veith["SMILES"].map(canonicalize)
    veith_valid = veith.loc[veith["canonical_smiles"].notna()].copy()

    ref_map: dict[str, list[dict[str, Any]]] = {}
    for row in veith_valid[["canonical_smiles", "source_index", "Y"]].to_dict("records"):
        ref_map.setdefault(row["canonical_smiles"], []).append({
            "source_index": int(row["source_index"]),
            "Y": int(row["Y"]),
        })

    overlap_indices: list[str] = []
    overlap_labels: list[str] = []
    overlap_counts: list[int] = []
    overlap_flags: list[bool] = []
    for canonical in structured["canonical_smiles"]:
        hits = ref_map.get(canonical, [])
        overlap_flags.append(bool(hits))
        overlap_indices.append(";".join(str(hit["source_index"]) for hit in hits))
        overlap_labels.append(";".join(str(hit["Y"]) for hit in hits))
        overlap_counts.append(len(hits))
    structured["overlaps_veith_exact_structure"] = overlap_flags
    structured["veith_matching_source_indices"] = overlap_indices
    structured["veith_matching_labels"] = overlap_labels
    structured["n_veith_exact_matches"] = overlap_counts

    # Candidate export retains original source fields plus harmonised labels.
    preferred = [
        "PUBCHEM_SID", "PUBCHEM_CID", SMILES_COL, "canonical_smiles",
        PHENOTYPE_COL, OUTCOME_COL, "PUBCHEM_ACTIVITY_SCORE",
        "Fit_CurveClass", "Efficacy", "Potency", "Curve_Description",
        "Compound QC", "Fit_CurveClass_numeric", "Efficacy_numeric",
        "curve_measurements_available", "paper_binary_label", "label_reason",
        "overlaps_veith_exact_structure", "veith_matching_source_indices",
        "veith_matching_labels", "n_veith_exact_matches"
    ]
    preferred = [c for c in preferred if c in structured.columns]
    structured[preferred].to_csv(OUT_DIR / "pubchem_AID_1919971_structure_resolved_candidates.csv", index=False)
    duplicate_audit.to_csv(OUT_DIR / "external_canonical_duplicates.csv", index=False)
    conflict_audit.to_csv(OUT_DIR / "external_label_conflicts.csv", index=False)

    overlap = structured.loc[structured["overlaps_veith_exact_structure"]].copy()
    non_overlap = structured.loc[~structured["overlaps_veith_exact_structure"]].copy()
    overlap[preferred].to_csv(OUT_DIR / "exact_structure_overlaps_with_veith.csv", index=False)
    non_overlap[preferred].to_csv(OUT_DIR / "nonoverlapping_external_candidates.csv", index=False)

    # A focused audit of records with a distinct activator phenotype.
    activators = structured.loc[structured[PHENOTYPE_COL].str.lower() == "activator"]
    activators[preferred].to_csv(OUT_DIR / "activator_records_for_sensitivity_analysis.csv", index=False)

    label_counts = structured["paper_binary_label"].value_counts().to_dict()
    overlap_label_counts = overlap["paper_binary_label"].value_counts().to_dict()
    nonoverlap_label_counts = non_overlap["paper_binary_label"].value_counts().to_dict()
    duplicate_structures = int(structured["canonical_smiles"].duplicated().sum())
    conflicts = len(conflict_audit)

    summary = [
        "PubChem AID 1919971 external-candidate curation audit",
        "======================================================",
        f"Raw PubChem assay records: {len(raw)}",
        f"Records with valid RDKit structures: {len(structured)}",
        f"Records without valid structures: {len(raw) - len(structured)}",
        f"Records with curve class and efficacy values: {int(has_curve_data.sum())}",
        f"Records without curve class and/or efficacy values: {int((~has_curve_data).sum())}",
        "",
        "Published binary rule: active if curve rank < 0 and efficacy > 50%; all others inactive.",
        f"Paper-rule active (Y=1): {int(label_counts.get(1, 0))}",
        f"Paper-rule inactive (Y=0): {int(label_counts.get(0, 0))}",
        f"Distinct Phenotype=Activator records retained as non-inhibitors: {len(activators)} (flagged separately)",
        "",
        f"Repeated canonical structures (additional rows beyond first): {duplicate_structures}",
        f"Canonical structures with conflicting labels: {conflicts}",
        "",
        f"Exact canonical-structure overlap with Veith: {len(overlap)}",
        f"Non-overlapping external candidates: {len(non_overlap)}",
        f"Overlapping records by label: Y=1 {overlap_label_counts.get(1, 0)}, Y=0 {overlap_label_counts.get(0, 0)}",
        f"Non-overlapping candidates by label: Y=1 {nonoverlap_label_counts.get(1, 0)}, Y=0 {nonoverlap_label_counts.get(0, 0)}",
        "",
        "IMPORTANT: These are candidate records, not yet a locked validation cohort.",
        "Exact canonical-SMILES matching does not identify salts, tautomers, or near-duplicates.",
        "Review overlap and chemical standardisation before running the locked model.",
        "No model predictions or metrics were calculated by this script.",
    ]
    (OUT_DIR / "curation_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")

    print("PubChem AID 1919971 external candidate curation")
    print("=" * 52)
    print(f"Raw assay records: {len(raw)}")
    print(f"Valid structure-resolved records: {len(structured)}")
    print(f"Curve class + efficacy available: {int(has_curve_data.sum())}")
    print(f"Missing curve data: {int((~has_curve_data).sum())}")
    print("\nPublished binary labels:")
    print(f"  Inhibitor (Y=1): {int(label_counts.get(1, 0))}")
    print(f"  Non-inhibitor (Y=0): {int(label_counts.get(0, 0))}")
    print(f"  Activator phenotype records flagged: {len(activators)}")
    print("\nStructure audit:")
    print(f"  Repeated canonical structures beyond first: {duplicate_structures}")
    print(f"  Conflicting structure labels: {conflicts}")
    print("\nExact canonical structure comparison with Veith:")
    print(f"  Exact overlaps: {len(overlap)}")
    print(f"  Non-overlapping candidates: {len(non_overlap)}")
    print(f"  Non-overlap Y=1: {nonoverlap_label_counts.get(1, 0)}")
    print(f"  Non-overlap Y=0: {nonoverlap_label_counts.get(0, 0)}")
    print(f"\nOutputs: {OUT_DIR.relative_to(ROOT)}")
    print("No model predictions were run. Review the overlap and curation files first.")

    if duplicate_structures or conflicts:
        print("WARNING: Resolve duplicate structures/label conflicts before locking the cohort.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
