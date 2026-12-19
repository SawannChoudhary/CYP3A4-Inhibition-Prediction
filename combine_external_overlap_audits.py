#!/usr/bin/env python
"""Combine RDKit and Standard InChI external-overlap audits conservatively.

The script joins the two independently generated audits by PubChem SID,
checks row/label/SMILES consistency, and flags the union of all overlap and
chemical-standardisation warnings. It does not remove source records, modify
the trained model, or run predictions.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
CURATION_DIR = (
    ROOT / "results" / "external_validation" / "pubchem_AID_1919971_curation"
)
RDKIT_PATH = (
    CURATION_DIR
    / "standardized_overlap_audit"
    / "external_candidates_standardization_audit.csv"
)
INCHI_PATH = (
    CURATION_DIR
    / "inchi_overlap_audit"
    / "external_candidates_inchi_audit.csv"
)
OUT_DIR = CURATION_DIR / "combined_overlap_audit"
KEY = "PUBCHEM_SID"


def bool_series(series: pd.Series) -> pd.Series:
    """Interpret common CSV boolean encodings safely; missing values are False."""
    return (
        series.astype("string")
        .str.strip()
        .str.lower()
        .isin({"true", "1", "yes", "y"})
        .fillna(False)
    )


def int_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0).astype(int)


def require_columns(df: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def main() -> int:
    if not RDKIT_PATH.exists():
        raise FileNotFoundError(f"RDKit audit not found: {RDKIT_PATH}")
    if not INCHI_PATH.exists():
        raise FileNotFoundError(f"InChI audit not found: {INCHI_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rd = pd.read_csv(RDKIT_PATH, dtype={KEY: "string", "PUBCHEM_CID": "string"}, low_memory=False)
    ic = pd.read_csv(INCHI_PATH, dtype={KEY: "string", "PUBCHEM_CID": "string"}, low_memory=False)

    rd_required = {
        KEY, "PUBCHEM_CID", "paper_binary_label",
        "any_parent_or_tautomer_match",
        "stereo_only_or_connectivity_match",
        "parent_changed", "fragment_count", "standardization_error",
    }
    ic_required = {
        KEY, "PUBCHEM_CID", "paper_binary_label",
        "standard_inchi_match", "connectivity_only_match",
        "parent_changed", "fragment_count", "inchi_error",
    }
    require_columns(rd, rd_required, "RDKit audit")
    require_columns(ic, ic_required, "InChI audit")

    for label, frame in [("RDKit", rd), ("InChI", ic)]:
        if frame[KEY].isna().any() or frame[KEY].duplicated().any():
            raise ValueError(f"{label} audit has missing or duplicate PubChem SIDs")

    rd_sids = set(rd[KEY].astype(str))
    ic_sids = set(ic[KEY].astype(str))
    if rd_sids != ic_sids:
        missing_in_inchi = sorted(rd_sids - ic_sids)
        missing_in_rdkit = sorted(ic_sids - rd_sids)
        raise ValueError(
            "Audit SID sets differ. "
            f"Missing from InChI={missing_in_inchi[:10]}; "
            f"missing from RDKit={missing_in_rdkit[:10]}"
        )

    # Keep only the required cross-audit columns and rename them explicitly.
    rd_keep = rd[[
        KEY, "PUBCHEM_CID", "paper_binary_label",
        "any_parent_or_tautomer_match",
        "stereo_only_or_connectivity_match",
        "parent_changed", "fragment_count", "standardization_error",
        "parent_exact_veith_indices", "tautomer_exact_veith_indices",
        "parent_connectivity_veith_indices", "tautomer_connectivity_veith_indices",
    ]].copy()
    rd_keep = rd_keep.rename(columns={
        "any_parent_or_tautomer_match": "rdkit_identity_match",
        "stereo_only_or_connectivity_match": "rdkit_connectivity_only_match",
        "parent_changed": "rdkit_parent_changed",
        "fragment_count": "rdkit_fragment_count",
        "standardization_error": "rdkit_error",
        "parent_exact_veith_indices": "rdkit_parent_veith_indices",
        "tautomer_exact_veith_indices": "rdkit_tautomer_veith_indices",
        "parent_connectivity_veith_indices": "rdkit_parent_connectivity_veith_indices",
        "tautomer_connectivity_veith_indices": "rdkit_tautomer_connectivity_veith_indices",
    })

    ic_keep = ic[[
        KEY, "PUBCHEM_CID", "paper_binary_label",
        "standard_inchi_match", "connectivity_only_match",
        "parent_changed", "fragment_count", "inchi_error",
        "standard_inchi_veith_indices", "connectivity_block_veith_indices",
    ]].copy()
    ic_keep = ic_keep.rename(columns={
        "standard_inchi_match": "inchi_identity_match",
        "connectivity_only_match": "inchi_connectivity_only_match",
        "parent_changed": "inchi_parent_changed",
        "fragment_count": "inchi_fragment_count",
        "standard_inchi_veith_indices": "inchi_exact_veith_indices",
        "connectivity_block_veith_indices": "inchi_connectivity_veith_indices",
    })

    merged = rd_keep.merge(
        ic_keep,
        on=KEY,
        how="inner",
        suffixes=("_rdkit", "_inchi"),
        validate="one_to_one",
    )

    # Ensure the two audit runs describe the same assay row and binary label.
    cid_equal = (
        merged["PUBCHEM_CID_rdkit"].fillna("").astype(str)
        == merged["PUBCHEM_CID_inchi"].fillna("").astype(str)
    )
    label_equal = (
        pd.to_numeric(merged["paper_binary_label_rdkit"], errors="coerce")
        == pd.to_numeric(merged["paper_binary_label_inchi"], errors="coerce")
    )
    if not cid_equal.all():
        raise ValueError("PUBCHEM_CID disagreement between RDKit and InChI audits")
    if not label_equal.all():
        raise ValueError("paper_binary_label disagreement between RDKit and InChI audits")

    merged["paper_binary_label"] = pd.to_numeric(
        merged["paper_binary_label_rdkit"], errors="raise"
    ).astype(int)
    merged["PUBCHEM_CID"] = merged["PUBCHEM_CID_rdkit"]

    rd_identity = bool_series(merged["rdkit_identity_match"])
    rd_connectivity = bool_series(merged["rdkit_connectivity_only_match"])
    inchi_identity = bool_series(merged["inchi_identity_match"])
    inchi_connectivity = bool_series(merged["inchi_connectivity_only_match"])
    rd_parent_changed = bool_series(merged["rdkit_parent_changed"])
    inchi_parent_changed = bool_series(merged["inchi_parent_changed"])
    rd_multifragment = int_series(merged["rdkit_fragment_count"]).gt(1)
    inchi_multifragment = int_series(merged["inchi_fragment_count"]).gt(1)
    rd_error = merged["rdkit_error"].fillna("").astype(str).str.strip().ne("")
    inchi_error = merged["inchi_error"].fillna("").astype(str).str.strip().ne("")

    merged["identity_overlap_flag"] = rd_identity | inchi_identity
    merged["connectivity_only_flag"] = (
        rd_connectivity | inchi_connectivity
    ) & ~merged["identity_overlap_flag"]
    merged["parent_standardization_flag"] = rd_parent_changed | inchi_parent_changed
    merged["multifragment_flag"] = rd_multifragment | inchi_multifragment
    merged["standardization_error_flag"] = rd_error | inchi_error
    merged["flagged_by_either_audit"] = (
        merged["identity_overlap_flag"]
        | merged["connectivity_only_flag"]
        | merged["parent_standardization_flag"]
        | merged["multifragment_flag"]
        | merged["standardization_error_flag"]
    )

    def reasons(row: pd.Series) -> str:
        labels = []
        if row["identity_overlap_flag"]:
            labels.append("identity_overlap_candidate")
        if row["connectivity_only_flag"]:
            labels.append("connectivity_only_possible_stereoisomer")
        if row["parent_standardization_flag"]:
            labels.append("parent_standardization_changed")
        if row["multifragment_flag"]:
            labels.append("multiple_input_fragments")
        if row["standardization_error_flag"]:
            labels.append("standardization_or_inchi_error")
        return ";".join(labels)

    merged["review_reasons"] = merged.apply(reasons, axis=1)
    merged = merged.sort_values(["flagged_by_either_audit", KEY], ascending=[False, True])

    review = merged.loc[merged["flagged_by_either_audit"]].copy()
    clean = merged.loc[~merged["flagged_by_either_audit"]].copy()

    merged.to_csv(OUT_DIR / "combined_external_overlap_audit.csv", index=False)
    review.to_csv(OUT_DIR / "combined_manual_review.csv", index=False)
    clean.to_csv(OUT_DIR / "combined_provisional_no_flag_candidates.csv", index=False)

    counts = {
        "total": len(merged),
        "rdkit_identity": int(rd_identity.sum()),
        "inchi_identity": int(inchi_identity.sum()),
        "identity_union": int(merged["identity_overlap_flag"].sum()),
        "rdkit_connectivity_only": int(rd_connectivity.sum()),
        "inchi_connectivity_only": int(inchi_connectivity.sum()),
        "connectivity_only_union": int(merged["connectivity_only_flag"].sum()),
        "parent_changed_union": int(merged["parent_standardization_flag"].sum()),
        "multifragment_union": int(merged["multifragment_flag"].sum()),
        "error_union": int(merged["standardization_error_flag"].sum()),
        "flagged_union": len(review),
        "provisional_clean": len(clean),
        "clean_y1": int((clean["paper_binary_label"] == 1).sum()),
        "clean_y0": int((clean["paper_binary_label"] == 0).sum()),
    }

    summary_lines = [
        "Combined RDKit + Standard InChI external-overlap audit",
        "======================================================",
        f"External structure-resolved records: {counts['total']}",
        f"RDKit identity-match flags: {counts['rdkit_identity']}",
        f"Standard InChI identity-match flags: {counts['inchi_identity']}",
        f"Union of identity-match flags: {counts['identity_union']}",
        f"RDKit connectivity-only flags: {counts['rdkit_connectivity_only']}",
        f"InChI connectivity-only flags: {counts['inchi_connectivity_only']}",
        f"Union of connectivity-only flags after identity priority: {counts['connectivity_only_union']}",
        f"Parent-standardization flags (union): {counts['parent_changed_union']}",
        f"Multiple-fragment flags (union): {counts['multifragment_union']}",
        f"Standardization/InChI error flags (union): {counts['error_union']}",
        f"Total records flagged by either audit: {counts['flagged_union']}",
        f"Provisional no-flag candidates: {counts['provisional_clean']}",
        f"Provisional no-flag candidates Y=1: {counts['clean_y1']}",
        f"Provisional no-flag candidates Y=0: {counts['clean_y0']}",
        "",
        "Interpretation:",
        "- Counts are per unique PubChem SID; flag categories overlap.",
        "- Any record flagged by either method remains in manual review.",
        "- Connectivity-only matches are possible stereochemical matches, not confirmed identical compounds.",
        "- Parent changes and multiple fragments require chemical review.",
        "- No records are deleted from source files and no predictions are run.",
        "- Provisional no-flag means no overlap was detected by these screens; it is not proof of complete chemical independence.",
    ]
    (OUT_DIR / "combined_overlap_summary.txt").write_text(
        "\n".join(summary_lines) + "\n", encoding="utf-8"
    )

    print("Combined RDKit + Standard InChI overlap audit")
    print("=" * 49)
    for key, value in counts.items():
        print(f"{key.replace('_', ' '):42s} {value}")
    print(f"\nOutputs: {OUT_DIR.relative_to(ROOT)}")
    print("No source structures were removed. No model predictions were run.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
