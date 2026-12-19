#!/usr/bin/env python
"""Audit PubChem AID 1919971 vs Veith using Standard InChI identity.

This complements the RDKit canonical-tautomer audit. Standard InChI performs
normalization that includes mobile-hydrogen/tautomer handling. The script does
not enumerate tautomer spaces, does not run predictions, and does not modify
source datasets. It compares standardized parent structures and records
stereochemistry-aware and connectivity-block matches separately.

Important: matches are flags for review, not automatic proof of duplicate
experimental samples. Multi-fragment records and changed parent structures are
flagged for review and are not included in the provisional clean candidate set.
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from rdkit import Chem
from rdkit.Chem import inchi
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(__file__).resolve().parent
CURATION_DIR = ROOT / "results" / "external_validation" / "pubchem_AID_1919971_curation"
EXTERNAL_PATH = CURATION_DIR / "pubchem_AID_1919971_structure_resolved_candidates.csv"
VEITH_PATH = ROOT / "data" / "raw" / "CYP3A4_Veith.csv"
OUT_DIR = CURATION_DIR / "inchi_overlap_audit"
SMILES_COL = "PUBCHEM_EXT_DATASOURCE_SMILES"


def make_identity(smiles: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "raw_canonical_isomeric": "",
        "fragment_count": None,
        "parent_changed": None,
        "parent_smiles_isomeric": "",
        "standard_inchi": "",
        "standard_inchikey": "",
        "inchikey_connectivity_block": "",
        "inchi_error": "",
    }
    if smiles is None or pd.isna(smiles) or not str(smiles).strip():
        out["inchi_error"] = "missing_smiles"
        return out
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        out["inchi_error"] = "invalid_smiles"
        return out
    try:
        raw = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        out["raw_canonical_isomeric"] = raw
        out["fragment_count"] = len(Chem.GetMolFrags(mol))

        # Parent standardization is used for identity comparison only.
        cleaned = rdMolStandardize.Cleanup(mol)
        parent = rdMolStandardize.FragmentParent(cleaned)
        parent = rdMolStandardize.Uncharger().uncharge(parent)
        Chem.SanitizeMol(parent)
        parent_smiles = Chem.MolToSmiles(parent, canonical=True, isomericSmiles=True)
        out["parent_smiles_isomeric"] = parent_smiles
        out["parent_changed"] = parent_smiles != raw

        # Standard InChI normalizes mobile-H tautomerism. Capture failures per row.
        standard_inchi = Chem.MolToInchi(parent, logLevel=None, treatWarningAsError=False)
        if not standard_inchi:
            out["inchi_error"] = "empty_standard_inchi"
            return out
        key = inchi.InchiToInchiKey(standard_inchi)
        if not key:
            out["inchi_error"] = "empty_inchikey"
            return out
        out["standard_inchi"] = standard_inchi
        out["standard_inchikey"] = key
        out["inchikey_connectivity_block"] = key.split("-")[0]
    except Exception as exc:
        out["inchi_error"] = f"{type(exc).__name__}: {exc}"
    return out


def build_index(df: pd.DataFrame, key_col: str, source_col: str, label_col: str,
                smiles_col: str) -> dict[str, list[dict[str, Any]]]:
    idx: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in df.to_dict("records"):
        key = row.get(key_col)
        if not key:
            continue
        label = row.get(label_col)
        idx[str(key)].append({
            "source_index": int(row[source_col]),
            "label": int(label) if pd.notna(label) and str(label).strip() else None,
            "smiles": str(row.get(smiles_col, "")),
        })
    return idx


def join_hits(hits: list[dict[str, Any]], field: str) -> str:
    return ";".join(str(item[field]) for item in hits) if hits else ""


def main() -> int:
    if not EXTERNAL_PATH.exists():
        raise FileNotFoundError(f"Run curate_pubchem_external.py first: {EXTERNAL_PATH}")
    if not VEITH_PATH.exists():
        raise FileNotFoundError(f"Veith dataset not found: {VEITH_PATH}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ext = pd.read_csv(EXTERNAL_PATH, dtype=str, low_memory=False)
    vei = pd.read_csv(VEITH_PATH)
    required_ext = {"PUBCHEM_SID", "PUBCHEM_CID", SMILES_COL, "paper_binary_label"}
    required_vei = {"SMILES", "Y"}
    if missing := sorted(required_ext - set(ext.columns)):
        raise ValueError(f"External candidate file missing columns: {missing}")
    if missing := sorted(required_vei - set(vei.columns)):
        raise ValueError(f"Veith file missing columns: {missing}")

    vei = vei.copy()
    vei["source_index"] = range(len(vei))
    vei["Y"] = pd.to_numeric(vei["Y"], errors="coerce")

    print("Generating parent Standard InChI identities (no tautomer enumeration)...", flush=True)
    ext_ids = pd.DataFrame([make_identity(x) for x in ext[SMILES_COL]])
    vei_ids = pd.DataFrame([make_identity(x) for x in vei["SMILES"]])
    ext_a = pd.concat([ext.reset_index(drop=True), ext_ids], axis=1)
    vei_a = pd.concat([vei.reset_index(drop=True), vei_ids], axis=1)

    for name, key_col in [
        ("standard_inchi", "standard_inchi"),
        ("standard_inchikey", "standard_inchikey"),
        ("connectivity_block", "inchikey_connectivity_block"),
    ]:
        idx = build_index(vei_a, key_col, "source_index", "Y", "SMILES")
        hits_all = [idx.get(str(k), []) if pd.notna(k) and k else [] for k in ext_a[key_col]]
        ext_a[f"{name}_match"] = [bool(h) for h in hits_all]
        ext_a[f"{name}_veith_indices"] = [join_hits(h, "source_index") for h in hits_all]
        ext_a[f"{name}_veith_labels"] = [join_hits(h, "label") for h in hits_all]
        ext_a[f"{name}_veith_smiles"] = [join_hits(h, "smiles") for h in hits_all]

    ext_a["inchi_identity_match"] = ext_a["standard_inchi_match"]
    ext_a["connectivity_only_match"] = (
        ext_a["connectivity_block_match"] & ~ext_a["standard_inchikey_match"]
    )
    ext_a["manual_review_required"] = (
        ext_a["inchi_identity_match"]
        | ext_a["connectivity_only_match"]
        | ext_a["parent_changed"].fillna(False)
        | ext_a["fragment_count"].fillna(0).astype(int).gt(1)
        | ext_a["inchi_error"].ne("")
    )

    ext_a.to_csv(OUT_DIR / "external_candidates_inchi_audit.csv", index=False)
    review = ext_a.loc[ext_a["manual_review_required"]].copy()
    review.to_csv(OUT_DIR / "inchi_manual_review.csv", index=False)
    clean = ext_a.loc[~ext_a["manual_review_required"]].copy()
    clean.to_csv(OUT_DIR / "no_detected_inchi_or_connectivity_overlap.csv", index=False)

    errors = int(ext_a["inchi_error"].ne("").sum())
    summary = [
        "PubChem AID 1919971 Standard InChI overlap audit",
        "================================================",
        f"External structure-resolved records: {len(ext_a)}",
        f"Veith benchmark records inspected: {len(vei_a)}",
        f"Standard InChI exact matches (tautomer-normalized, stereo-aware): {int(ext_a['standard_inchi_match'].sum())}",
        f"Standard InChIKey exact matches: {int(ext_a['standard_inchikey_match'].sum())}",
        f"InChIKey connectivity-block matches (stereo-insensitive): {int(ext_a['connectivity_block_match'].sum())}",
        f"Connectivity-only matches: {int(ext_a['connectivity_only_match'].sum())}",
        f"Records with parent changed by standardization: {int(ext_a['parent_changed'].fillna(False).sum())}",
        f"Multi-fragment input records: {int(ext_a['fragment_count'].fillna(0).astype(int).gt(1).sum())}",
        f"InChI errors: {errors}",
        f"Records requiring review: {int(ext_a['manual_review_required'].sum())}",
        f"Records with no detected identity/connectivity overlap and no other flags: {len(clean)}",
        "",
        "Notes:",
        "- Standard InChI applies mobile-H tautomer normalization; it avoids RDKit tautomer-space enumeration.",
        "- Connectivity-block matches ignore stereochemistry and are flagged for manual review.",
        "- Parent changes and multi-fragment inputs are flagged for chemical review.",
        "- No records are automatically removed from the source datasets.",
        "- No model predictions are run; outputs are provisional curation evidence only.",
    ]
    (OUT_DIR / "inchi_overlap_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")

    print("\nStandard InChI overlap audit")
    print("============================")
    print(f"External structure-resolved records: {len(ext_a)}")
    print(f"Veith benchmark records inspected: {len(vei_a)}")
    print(f"Standard InChI exact matches: {int(ext_a['standard_inchi_match'].sum())}")
    print(f"Standard InChIKey exact matches: {int(ext_a['standard_inchikey_match'].sum())}")
    print(f"Connectivity-block matches: {int(ext_a['connectivity_block_match'].sum())}")
    print(f"Connectivity-only matches: {int(ext_a['connectivity_only_match'].sum())}")
    print(f"Parent changed: {int(ext_a['parent_changed'].fillna(False).sum())}")
    print(f"Multi-fragment inputs: {int(ext_a['fragment_count'].fillna(0).astype(int).gt(1).sum())}")
    print(f"InChI errors: {errors}")
    print(f"Records requiring review: {int(ext_a['manual_review_required'].sum())}")
    print(f"No detected identity/connectivity overlap and no other flags: {len(clean)}")
    print(f"Outputs: {OUT_DIR.relative_to(ROOT)}")
    print("No model predictions were run.")

    if errors:
        print("WARNING: Resolve InChI errors before final cohort selection.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
